"""Check historical input identity and compare the frozen multi-layer release experiments."""

import argparse
import csv
import hashlib
import importlib
import tempfile
from pathlib import Path

from retest_vllm.baseline import report as t8_report

T2 = importlib.import_module("retest_vllm.01_direct_grouped.report")
T2_REPEAT = importlib.import_module("retest_vllm.01_direct_grouped.compare_repeat")
ROOT = Path(__file__).resolve().parents[3]
ARCHIVE = ROOT / "retest_vllm"
T2_RAW = ARCHIVE / "01_direct_grouped/raw"


def key(row):
    return row["kind"], row["layer"], row["group"], row["step"]


def same_release(a, b):
    for name in ("vllm", "commit", "source_sha256", "torch", "cuda", "triton", "device"):
        assert a["native"][name] == b["native"][name], name


def t2(replay, out):
    selected = {"N0/NX", "F0/FX", "F0/F_group_separate", "F_group_separate/FX", "best_native"}
    runs = [
        ("archived", T2_RAW / "results.json.gz"),
        ("archived_sensor", T2_RAW / "confirm_sensor.json.gz"),
        ("phase1", replay),
    ]
    counts = []
    cells = []
    totals = []
    trials = []
    original = None
    archive_digest = hashlib.sha256(runs[0][1].read_bytes()).hexdigest()
    for version, path in runs:
        d = T2.load(path)
        rows, items, invalid, bad_routes = T2_REPEAT.results(d)
        if original is None:
            original = d
            identities = {key(r): r["routes"] for r in rows}
        else:
            assert d["start_archive_sha256"] == archive_digest
        same_release(original, d)
        assert original["selected"] == d["selected"] and original["tuned"] == d["tuned"]
        assert identities == {key(r): r["routes"] for r in rows} and len(rows) == 40
        items = [r for r in items if r["contrast"] in selected]
        trials.extend(dict(run=version, **r) for r in items)
        cells.extend(dict(run=version, **r) for r in T2.summaries(items))
        totals.extend(dict(run=version, **r) for r in T2.aggregates(items))
        counts.append(dict(run=version, groups=len(rows), output_failures=",".join(sorted(invalid)),
                           router_failures=",".join(sorted(bad_routes))))
    for name, records in (("t2_checks", counts), ("t2_cells", cells),
                          ("t2_totals", totals), ("t2_trials", trials)):
        T2.write_records(out / (name + ".csv"), records)


def t8(replay, out):
    original = t8_report.read(ARCHIVE / "baseline/raw/new.json.gz")
    rerun = t8_report.read(replay)
    same_release(original, rerun)
    before = {key(r): (r["x_hash"], r["schedules"], r["matched_config"]) for r in original["rows"]}
    after = {key(r): (r["x_hash"], r["schedules"], r["matched_config"]) for r in rerun["rows"]}
    assert before == after and len(before) == 30
    cells = []
    trials = []
    for version, path in (("archived", ARCHIVE / "baseline/raw/new.json.gz"), ("phase1", replay)):
        with tempfile.TemporaryDirectory() as tmp:
            t8_report.render([path], Path(tmp))
            for name, destination in (("contrasts", cells), ("trials", trials)):
                with (Path(tmp) / (name + ".csv")).open(encoding="utf8", newline="") as f:
                    for r in csv.DictReader(f):
                        if r["contrast"] in {"C/split", "split/D", "five/D"}:
                            destination.append(dict(run=version, **r))
    t8_report.write(out / "t8_cells.csv", cells)
    t8_report.write(out / "t8_trials.csv", trials)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("shape", choices=("t2", "t8"))
    p.add_argument("replay", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (t2 if args.shape == "t2" else t8)(args.replay, args.out)
