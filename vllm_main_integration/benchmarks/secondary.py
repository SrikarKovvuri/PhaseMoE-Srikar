"""Select the fastest numerically eligible native-router alternative using development data only."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean


def freeze(directory):
    raw = (directory / "frozen.json").read_bytes()
    result = {"development_sha256": hashlib.sha256(raw).hexdigest(), "small_batch": {}}
    for t, trained in json.loads(raw).items():
        scores = {}
        for tag in ("A", "B", "E", "F", "G", "G_native"):
            if tag in trained["configs"]:
                idx = trained["tile_space"].index(trained["configs"][tag])
                scores[tag] = mean(trained["scores"][tag][idx])
        result["small_batch"][t] = {
            "winner": min(scores, key=scores.get),
            "development_mean_event_us": scores,
        }
    with (directory / "frozen_native_policy.json").open("x") as f:
        json.dump(result, f, indent=2)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    print(freeze(p.parse_args().directory))
