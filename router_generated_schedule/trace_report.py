"""Check the actual downstream launch sequence of each matched public-operator ablation."""

import argparse
import csv
import gzip
import json
from pathlib import Path


def summarize(row):
    trace = row["trace"]
    events = trace["events"]
    seq = {}
    for item in trace["schedule"]:
        tag = item["tag"]
        markers = [
            e for e in events if e["name"].startswith("_profile_guard_") and e["grid"][0] == tag
        ]
        assert [e["name"] for e in markers] == ["_profile_guard_open", "_profile_guard_close"]
        start = markers[0]["ts_us"] + markers[0]["dur_us"]
        stop = markers[1]["ts_us"]
        inside = [
            e
            for e in events
            if start - 0.05 <= e["ts_us"] < stop and not e["name"].startswith("_profile_guard_")
        ]
        assert all(e["stream"] == markers[0]["stream"] for e in inside)
        signature = [(e["name"], e["grid"]) for e in inside]
        assert signature == seq.setdefault(item["method"], signature)

    def lookup(arm):
        tag = row["aliases"].get("matched/" + arm, "matched/" + arm)
        return seq[tag + "/full/graph"]

    def tail(arm):
        s = lookup(arm)
        # gate/up GEMM, activation, down GEMM and weighted sum are the last four activities.
        assert len(s) >= 4 and all("fused_moe_kernel" in s[i][0] for i in (-4, -2)), s
        return s[-4:]

    arms = ["A", "native", "C", "C_parallel", "free_native"]
    if row["t"] >= 3:
        arms += ["B", "D", "D_parallel"]
    if row["t"] == 2:
        arms += ["A_group", "B_group", "C_group", "D_group"]
    if row["t"] == 8:
        arms += ["P0", "P1", "P0_parallel", "P1_parallel", "free_packed"]
    for arm in arms:
        ref = (
            "P0"
            if arm.startswith("P") or arm == "free_packed"
            else "A_group"
            if arm.endswith("_group")
            else "A"
        )
        equal = tail(arm) == tail(ref)
        if not equal:
            raise ValueError(f"Downstream kernels or grid mismatch at T={row['t']} {arm}/{ref}")
        sequence = lookup(arm)
        yield dict(
            t=row["t"],
            arm=arm,
            consumer_reference=ref,
            consumer_matches=equal,
            launches=len(sequence),
            producer_launches=len(sequence) - 4,
            gate_grid=json.dumps(sequence[-4][1]),
            down_grid=json.dumps(sequence[-2][1]),
            producer_kernels=json.dumps([name for name, _ in sequence[:-4]]),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with gzip.open(args.raw, "rt") as stream:
        raw = json.load(stream)
    assert raw["status"] == "complete"
    rows = [entry for row in raw["rows"] for entry in summarize(row)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "matched downstream sequences verified")
