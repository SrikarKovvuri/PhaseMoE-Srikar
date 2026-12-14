"""Fresh E256/T8 routes on a new allocation, with no new Triton search."""

import argparse
from pathlib import Path

from .audit import audit_orders, verify_row
from .design import frozen_specs, read, samples, write
from .reduce import reduce, save
from .uncertainty import contrasts, interval

BANK = {
    "uniform": range(401, 426),
    "disjoint": range(451, 456),
    "moderate": range(461, 466),
    "identical": range(471, 476),
}


def run(a):
    import torch

    from .run import Study, manifest

    a.smoke = False
    a.no_profile = False
    study = Study(a)
    # The production harness initializes the historical benchmark module search path.
    from common import TelemetryLog

    choice = read(a.out.parent / "kernel/selection_e256_t8.json")
    runtime = manifest()
    reference = read(a.out.parent / "kernel/runtime.json")
    # JSON deserializes torch's (major, minor) capability tuple as a list.
    assert tuple(reference["capability"]) == tuple(runtime["capability"])
    assert all(reference[k] == runtime[k] for k in ("device", "packages", "fused_moe_sha256"))
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    with torch.inference_mode(), TelemetryLog(a.out / "telemetry.csv"):
        write(a.out / "runtime.json", runtime)
        write(a.out / "selection_e256_t8.json", choice)
        study.begin("synthetic", 256, 8)
        assert study.bundle.info["automatic"]["backend"] == choice["backend"]
        specs = frozen_specs(choice)
        for family, seeds in BANK.items():
            study.checkpoint(
                "e256_" + family,
                lambda: (study.run_case(specs, "synthetic", family, i, rounds=50) for i in seeds),
            )


def verify(root):
    selection = read(root / "selection_e256_t8.json")
    assert selection == read(root.parent / "kernel/selection_e256_t8.json")
    specs = frozen_specs(selection)
    old = read(root.parent / "kernel/raw/e256_t8.json.gz")
    before = {r["inputs"][0] for r in old}
    report = {}
    records = []
    for family, seeds in BANK.items():
        rows = read(root / "raw" / ("e256_" + family + ".json.gz"))
        n, count, calls = audit_orders(rows)
        assert [r["group"] for r in rows] == list(seeds)
        assert n == len(seeds) and count == 50 * n
        for r in rows:
            assert not verify_row(r) and r["family"] == family
            assert r["inputs"][0] not in before
            for arm, spec in specs.items():
                assert list(spec) == r["specs"][arm]
                assert len(samples(r, arm)) == 50
        report[family] = dict(cases=n, rounds=count, calls=calls)
        records.extend(paired(rows, family))
    save(root / "matched.csv", records)
    write(root / "audit.json", report)
    print(report)
    reduce(root)
    contrasts(root)


def paired(rows, family):
    from statistics import median

    # Uniform routes are 5 successive blocks of 5 seeds. Controls use one seed per block.
    for reference in ("A", "Bm", "Cm", "auto"):
        if reference not in rows[0]["specs"]:
            continue
        for arm in ("Bm", "Cm", "Dm", "D"):
            if arm == reference:
                continue
            worst = []
            output = []
            for clock in ("event", "wall"):
                pairs = [
                    (median(samples(r, reference, clock)), median(samples(r, arm, clock)))
                    for r in rows
                ]
                step = len(rows) // 5
                groups = [
                    tuple(map(sum, zip(*pairs[i : i + step], strict=True)))
                    for i in range(0, len(rows), step)
                ]
                result = interval(pairs)
                wins = [x / y >= 1.05 for x, y in groups]
                worst.append(wins)
                output.append(
                    dict(
                        family=family,
                        baseline=reference,
                        arm=arm,
                        clock=clock,
                        cases=len(rows),
                        saved_us=sum(x - y for x, y in pairs) / len(rows),
                        ratio=result["speedup"],
                        low=result["low"],
                        high=result["high"],
                        min_seed=result["min_group"],
                        max_seed=result["max_group"],
                        group_ratios=" ".join(f"{x / y:.6f}" for x, y in groups),
                    )
                )
            passes = sum(a and b for a, b in zip(*worst, strict=True))
            for rec in output:
                yield dict(**rec, groups_passing_both=passes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if args.audit:
        verify(args.out)
    else:
        run(args)
