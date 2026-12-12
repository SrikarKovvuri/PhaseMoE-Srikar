"""Summarize the one-token ablations without importing PyTorch or using a GPU."""

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path
from statistics import median


def summarize(path):
    with gzip.open(path, "rt") as stream:
        data = json.load(stream)
    if data["kind"] != "direct_indexed_ablate" or data["status"] != "complete":
        raise ValueError("Expected a completed direct-indexed ablation")
    rows = data["rows"]
    for variant in rows[0]["row_grids"]:
        entry = {"variant": variant, "row_grid": rows[0]["row_grids"][variant]}
        for mode in ("eager", "graph"):
            for clock in ("event", "wall"):
                samples = [
                    median(row["timing"][mode]["samples_us"][variant][clock]) for row in rows
                ]
                name = f"{mode}_{clock}"
                entry[f"{name}_us"] = round(median(samples), 2)
                entry[f"{name}_min_us"] = round(min(samples), 2)
                entry[f"{name}_max_us"] = round(max(samples), 2)
        for stage in ("gate", "down", "combine"):
            trials = [
                median(row["stage_graph"][stage]["samples_us"][variant]["event"]) for row in rows
            ]
            entry[f"{stage}_graph_event_us"] = round(median(trials), 2)
        entry["retained_workspace_bytes"] = rows[0]["workspace_bytes"][variant]
        yield entry


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path(__file__).parent / "raw" / "ablation.json.gz"
    parser.add_argument("path", nargs="?", type=Path, default=default)
    entries = list(summarize(parser.parse_args().path))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(entries[0]))
    writer.writeheader()
    writer.writerows(entries)
