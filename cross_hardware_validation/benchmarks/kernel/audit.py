"""Independently verify raw Phase 2A archives after download, without CUDA."""

import argparse
import hashlib
from collections import Counter
from pathlib import Path

from implicit_grouping.benchmarks.audit import routes
from retest_vllm.verify_archives import audit as audit_orders

from .design import choose, frozen_specs, read, write


def verify_row(r):
    e, t = r["experts"], r["tokens"]
    assert r["path"]["experts"] == e and r["path"]["id_shape"] == [t, 8]
    assert len(set(r["inputs"])) == 2
    for ids, occ in zip(r["ids"], r["occupancy"], strict=True):
        assert routes.occupancy(ids, e, r["path"]["config"]["BLOCK_SIZE_M"]) == occ
    if r["cohort"] is None:
        assert routes.routes(e, t, r["family"], r["group"]) == r["ids"][0]
    names = set(r["specs"])
    assert names == set(r["checks"])
    assert ("auto" in names) == r["controlled"]
    assert {k + "/graph" for k in names} == set(r["timing"]["samples_us"])
    assert all(len(cases) == 2 for cases in r["checks"].values())
    errors = []
    for name, cases in r["checks"].items():
        tag, tile = r["specs"][name]
        for ck in cases:
            if not ck["passed"]:
                errors.append(name)
                continue
            assert ck["replay_bitwise"] and ck["exact_ids"]
            for k in ("historical", "native", "fp32"):
                assert ck[k]["finite"] and ck[k]["relative_l2"] <= 0.01
                assert ck[k]["fraction_outside_element_tolerance"] == 0
            if tag in ("D_parallel", "C_parallel"):
                assert ck["route_pass"] and ck["prob_close"]
            else:
                assert ck["exact_probs"]
            if tag in ("builder", "owner"):
                assert ck["projection_bitwise"] == [True, True] and ck["grouped_bitwise"]
        if tag == "owner":
            assert tile["BLOCK_SIZE_M"] in (16, 32) and t <= tile["BLOCK_SIZE_M"]
    return errors


def verify_freeze(root, label):
    file = "selection.json" if label == "real_t2" else f"selection_{label}.json"
    selection = read(root / file)
    screen, training = [read(root / "raw" / f"{s}_{label}.json.gz") for s in ("screen", "tune")]
    replay = choose(training, screen, selection["catalog"], "BCDE")
    for key in ("selected", "stock", "configs", "candidate_ranking", "scores_us", "invalid"):
        assert selection[key] == replay[key], (label, key)
    return selection


def verify(root, old):
    smoke = read(root / "runtime.json")["smoke"]
    historical = {}
    if old is not None:
        historical = {
            r["inputs"][0]: r
            for r in read(old)["rows"]
            if r["kind"].startswith(("templated_", "varied_"))
        }
        assert len(historical) == 60
    checked, drifts = [], []
    files = {}
    seen = set()
    development = set()
    confirmed = set()
    dispatch = Counter()
    for path in sorted((root / "raw").glob("*.json.gz")):
        rows = read(path)
        blocks, rounds, calls = audit_orders(rows)
        assert len(rows) == blocks and blocks > 0
        failures = Counter()
        split = rows[0]["split"]
        test = split not in ("tune", "screen")
        label = (
            f"real_t{rows[0]['tokens']}"
            if split in ("real", "overlap")
            else path.name.split(".")[0]
        )
        if test:
            selection = verify_freeze(root, label)
            expected = frozen_specs(selection)
        for r in rows:
            failures.update(verify_row(r))
            assert r["split"] == split
            num_rounds = 3 if smoke else (25 if split == "synthetic" else (50 if test else 12))
            assert len(r["timing"]["orders"]) == num_rounds
            if not test:
                development.update(r["inputs"])
                continue
            key = tuple(
                r[k] for k in ("split", "cohort", "family", "group", "layer", "tokens", "experts")
            )
            assert key not in seen
            seen.add(key)
            confirmed.add(r["inputs"][0])
            dispatch[r["path"]["path"]] += 1
            for arm, (tag, config) in expected.items():
                assert r["specs"][arm] == [tag, config], (path.name, key, arm)
            if split == "real" and r["tokens"] == 2:
                assert r["group"] in range(2, 7)
                checked.append(r["inputs"][0])
                if old is not None:
                    prior = historical[r["inputs"][0]]
                    assert r["inputs"] == prior["inputs"]
                    if r["ids"][0] != prior["ids"][0]:
                        drifts.append(r["inputs"][0])
        files[path.name] = dict(
            cases=blocks,
            rounds=rounds,
            calls=calls,
            checks=sum(2 * len(r["specs"]) for r in rows),
            numerical_failures=dict(failures),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
    assert not confirmed.intersection(development), "Training data overlaps confirmation"
    assert len(set(checked)) == len(checked) == (4 if smoke else 60)
    report = dict(
        smoke=smoke,
        real_t2_cases=len(checked),
        triton_dispatch_cases=dict(dispatch),
        phase15_fingerprints_checked=old is not None,
        changed_routes=drifts,
        totals={
            k: sum(d[k] for d in files.values()) for k in ("calls", "rounds", "cases", "checks")
        },
        files=files,
    )
    write(root / "audit.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--prior", type=Path, default=Path("implicit_grouping/results/raw/real.json.gz")
    )
    args = parser.parse_args()
    report = verify(args.root, args.prior)
    print(report["totals"], "changed routes", len(report["changed_routes"]))
    print(
        "Failed checks",
        sum(sum(d["numerical_failures"].values()) for d in report["files"].values()),
    )
