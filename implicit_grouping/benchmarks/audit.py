"""Independent CPU audit of metadata, serialized checks, trial pairing and clocks."""

import argparse
import csv
import gzip
import json
from datetime import datetime
from importlib import import_module
from pathlib import Path
from statistics import median

from retest_vllm.verify_archives import main as manifest

from .reduce import ROOT, write

routes = import_module("implicit_grouping.02_configuration_sweep.routes")


def clocks(path, rows):
    # nvidia-smi writes local timestamps. Use the benchmark's local timezone.
    spans = [(r["timing"]["round_start_epoch_s"][0], r["timing"]["finish_epoch_s"]) for r in rows]
    samples = []
    with path.open() as f:
        for record in list(csv.reader(f))[1:]:
            when = datetime.strptime(record[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
            if any(a <= when <= b for a, b in spans):
                samples.append([float(record[i].split()[0]) for i in (2, 3, 5, 6)])
    out = {"timed_samples": len(samples)}
    for name, values in zip(("degC", "W", "MHz", "mem_MHz"), zip(*samples)):
        out.update(
            {
                name + "_min": min(values),
                name + "_median": median(values),
                name + "_max": max(values),
            }
        )
    return out


def verify(row, run):
    e, t = row["experts"], row["tokens"]
    assert row["path"]["path"] == ("direct" if 4 * t * 8 <= e else "grouped")
    assert row["path"]["experts"] == e and row["path"]["id_shape"] == [t, 8]
    assert len(set(row["inputs"])) == 2
    for ids, occ in zip(row["ids"], row["occupancy"]):
        assert routes.occupancy(ids, e, row["path"]["config"]["BLOCK_SIZE_M"]) == occ
    if row["kind"] in routes.FAMILIES or row["kind"].startswith("overlap_"):
        assert row["ids"][0] == routes.routes(e, t, row["kind"], row["group"])
    if run.startswith(("confirm", "neighbors", "uniform")):
        assert row["group"] not in (101, 102)
    assert set(row["checks"]) == set(row["specs"])
    assert {n + "/graph" for n in row["checks"]} == set(row["timing"]["samples_us"])
    total = 0
    for name, checks in row["checks"].items():
        tag = row["specs"][name][0]
        assert len(checks) == 2
        for ck in checks:
            total += 1
            assert ck["passed"] and ck["replay_bitwise"] and ck["exact_ids"]
            for field in ("fp32", "native", "historical"):
                error = ck[field]
                assert error["finite"] and error["relative_l2"] <= 0.01
                assert error["fraction_outside_element_tolerance"] == 0
            if "route_pass" in ck:
                assert ck["route_pass"] and ck["prob_close"]
            else:
                assert ck["exact_probs"]
            if tag in ("owner", "warp", "builder", "free", "parallel_owner"):
                assert ck["projection_bitwise"] == [True, True] and ck["grouped_bitwise"]
    return total


def main(root):
    raw = root / "raw"
    archives = manifest(raw)
    sensors = []
    for filename, info in archives.items():
        assert info["status"] == "complete", filename
        path = raw / filename
        with gzip.open(path, "rt") as f:
            data = json.load(f)
        rows = data["rows"]
        run = filename.split(".")[0]
        if run.startswith("profile"):
            assert all(c["passed"] for r in rows for c in r["checks"].values())
            continue
        info["input_method_checks"] = sum(verify(r, run) for r in rows)
        if run.startswith(
            ("confirm", "neighbors", "real", "overlap", "uniform", "matched", "router", "warp")
        ):
            assert all(len(r["timing"]["orders"]) == 50 for r in rows)
        sensors.append(dict(run=run, **clocks(path.with_suffix(".telemetry.csv"), rows)))
    write(root / "clocks.csv", sensors)
    (root / "manifest.json").write_text(json.dumps(archives, indent=2) + "\n")
    for field in ("timed_calls", "paired_rounds", "input_method_checks"):
        print(field, sum(info.get(field, 0) for info in archives.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    main(parser.parse_args().root)
