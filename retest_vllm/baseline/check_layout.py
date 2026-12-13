"""Compare actual native-align and specialized schedule bytes for every measured route."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import torch

from router_generated_schedule import native
from router_generated_schedule.producers import write_schedule
from router_generated_schedule.schedule_oracle import check_grouped


def digest(x):
    return hashlib.sha256(x.cpu().contiguous().numpy().tobytes()).hexdigest()


@torch.inference_mode()
def verify(paths):
    rows = []
    for p in paths:
        with gzip.open(p, "rt") as f:
            data = json.load(f)
        for row in data["rows"]:
            cfg = row["matched_config"]
            for state, meta in enumerate(row["schedules"]):
                ids = torch.tensor(meta["ids"], device="cuda", dtype=torch.int32)
                g = native.prepare_assignment(ids, cfg, grouped=True)
                s = native.allocate_assignment(ids, cfg)
                for v in s:
                    v.fill_(-123456)
                write_schedule(ids, *s, bm=cfg["BLOCK_SIZE_M"])
                for a in (s, g):
                    check_grouped(
                        ids.cpu().numpy(), *(v.cpu().numpy() for v in a), cfg["BLOCK_SIZE_M"]
                    )
                n = int(g[2].item())
                nt = n // cfg["BLOCK_SIZE_M"]
                rows.append(
                    dict(
                        kind=row["kind"],
                        layer=row["layer"],
                        group=row["group"],
                        state=state,
                        count=n,
                        live_owner_exact=torch.equal(g[1][:nt], s[1][:nt]),
                        live_rows_exact=torch.equal(g[0][:n], s[0][:n]),
                        count_exact=torch.equal(g[2], s[2]),
                        native_rows_sha=digest(g[0][:n]),
                        special_rows_sha=digest(s[0][:n]),
                        ids_capacity=g[0].numel(),
                        owners_capacity=g[1].numel(),
                    )
                )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    checks = verify(args.archives)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(checks, f, indent=2)
        f.write("\n")
    print(
        len(checks),
        "cases;",
        sum(r["live_rows_exact"] and r["live_owner_exact"] and r["count_exact"] for r in checks),
        "exact live layouts",
    )
