"""Check that the second operating period reuses inputs, routes and paired permutations."""

import argparse
import json
from pathlib import Path

from .reduce import ROOT, load, write


def main(root):
    results = []
    for name in ("real", "confirm_e64", "confirm_e128", "confirm_e256"):
        relative = Path("raw", name + ".json.gz")
        first = load(root / relative)
        second = load(root / "repeat" / relative)
        for a, b in zip(first, second, strict=True):
            for key in ("experts", "tokens", "layer", "kind", "group", "inputs", "ids", "probs"):
                if a[key] != b[key]:
                    raise AssertionError((name, a["group"], key))
            if a["timing"]["orders"] != b["timing"]["orders"]:
                raise AssertionError((name, a["group"], "pairing"))
        label = "real" if name == "real" else f"e{a['experts']}_t{a['tokens']}"
        files = [p / f"frozen_{label}.json" for p in (root, root / "repeat")]
        old, new = [json.loads(p.read_text()) for p in files]
        assert old["catalog"] == new["catalog"]
        for method in old["selected"]:
            results.append(
                dict(
                    run=name,
                    matched_cases=len(first),
                    method=method,
                    original=old["selected"][method],
                    repeat=new["selected"][method],
                )
            )
    write(root / "repeat" / "comparison.csv", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    main(p.parse_args().root)
