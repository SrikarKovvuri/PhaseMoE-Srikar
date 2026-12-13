"""Verify round pairing and report source/status hashes from saved experiment archives."""

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path


def audit(tree):
    """Count timing blocks, paired rounds and calls. Reject incomplete sample arrays."""
    if isinstance(tree, list):
        children = tree
    elif isinstance(tree, dict):
        if "orders" in tree and "samples_us" in tree:
            s, orders = tree["samples_us"], tree["orders"]
            if not s or not orders:
                raise ValueError("Empty timing block")
            for order in orders:
                if len(order) != len(s) or set(order) != set(s):
                    raise ValueError("Sample round has missing, duplicate, or extra arms")
            for key, arrays in s.items():
                for clock in ("event", "wall"):
                    a = arrays[clock]
                    if len(a) != len(orders) or not all(math.isfinite(v) and v >= 0 for v in a):
                        raise ValueError(f"Invalid {clock} samples for {key}")
            return 1, len(orders), len(s) * len(orders)
        children = tree.values()
    else:
        return 0, 0, 0
    total = [0, 0, 0]
    for child in children:
        if isinstance(child, (list, dict)):
            for i, n in enumerate(audit(child)):
                total[i] += n
    return tuple(total)


def main(root):
    files = {}
    for p in sorted(root.glob("**/*.json.gz")):
        with gzip.open(p, "rt") as f:
            d = json.load(f)
        n, rounds, calls = audit(d)
        files[p.relative_to(root).as_posix()] = dict(
            status=d.get("status", "unmarked"),
            timing_blocks=n,
            paired_rounds=rounds,
            timed_calls=calls,
            sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
        )
    return files


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    text = json.dumps(main(a.root), indent=2) + "\n"
    if a.out:
        a.out.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
