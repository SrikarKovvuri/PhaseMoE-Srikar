"""Read the projection pairs in the order marked by cudaProfilerStart."""

import csv
import json
from pathlib import Path

from .counters import METRICS

ROOT = Path(__file__).resolve().parents[1] / "results"


def rows(root):
    path = root / "replicate/counters"
    targets = json.loads((path / "targets.json").read_text())
    records = {}
    with (path / "projections.log").open(encoding="utf8") as f:
        for row in csv.DictReader(line for line in f if line.startswith('"')):
            if row["Metric Name"] not in METRICS:
                continue
            record = records.setdefault(int(row["ID"]), {"kernel": row["Kernel Name"]})
            record[row["Metric Name"]] = float(row["Metric Value"].replace(",", ""))
    assert len(records) == 2 * len(targets) == 18
    for i, target in enumerate(targets):
        ids = [eid for selection in target["ids"] for eid in selection]
        for j, projection in enumerate(target["order"]):
            metrics = records[2 * i + j]
            assert all(m in metrics for m in METRICS)
            yield dict(
                gpu=root.name,
                workload=target["workload"],
                layer=target["layer"],
                active=len(set(ids)),
                arm=target["arm"],
                projection=projection,
                **metrics,
            )


def main():
    data = [record for gpu in ("h100", "l40s") for record in rows(ROOT / gpu)]
    out = ROOT / "comparison/counters.csv"
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


if __name__ == "__main__":
    main()
