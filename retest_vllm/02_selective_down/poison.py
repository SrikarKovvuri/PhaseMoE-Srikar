"""Exercise selector workspace overwrites on alternating fresh and reused graph inputs."""

import argparse
import importlib
import json
from pathlib import Path

import torch

from retest_vllm.route_controls import records
from router_generated_schedule import native
from router_generated_schedule.measure import graph
from router_generated_schedule.schedule_oracle import check_grouped

from .kernels import _classify


@torch.inference_mode()
def run():
    policy = importlib.import_module("retest_vllm.01_direct_grouped.adaptive")
    rows = []
    cfg = native.get_config(2)
    ids = torch.empty((2, 8), dtype=torch.int32, device="cuda")
    arr = native.allocate_assignment(ids, cfg)
    # Ambiguous overlap-one boundary is included in the grouped side of the frozen rule.
    mask = 510

    def forward():
        return policy._prepare[(1,)](ids, *arr, cfg["BLOCK_SIZE_M"], mask)

    ids.copy_(torch.arange(16, device="cuda").reshape(2, 8))
    fg, _ = graph(forward)
    for seed in range(2):
        for item in records(seed):
            if item["family"] != "overlap":
                continue
            ids.copy_(torch.tensor(item["ids"], device="cuda", dtype=torch.int32))
            for t in arr:
                t.fill_(-777)
            fg.replay()
            if item["level"]:
                check_grouped(
                    ids.cpu().numpy(), *(t.cpu().numpy() for t in arr), cfg["BLOCK_SIZE_M"]
                )
            else:
                assert torch.equal(ids.flatten(), arr[1])
                assert arr[2].item() == -16 * cfg["BLOCK_SIZE_M"]
            rows.append(
                {"case": item["case"], "level": item["level"], "seed": seed, "passed": True}
            )
    ids = torch.arange(64, device="cuda", dtype=torch.int32).view(8, 8)
    owners = ids.new_empty((64,))
    heavy = torch.empty_like(owners)
    flags = ids.new_empty((64,), dtype=torch.uint8)
    for divert in (0, 1):
        cg, _ = graph(lambda: _classify[(1,)](ids, owners, heavy, flags, divert))
        for seed in (0, 1):
            for rec in records(seed):
                if rec["family"] not in ("singletons", "matched_overlap") and rec["case"] not in (
                    "all_shared",
                    "disjoint",
                    "four_buckets",
                ):
                    continue
                ids.copy_(torch.tensor(rec["ids"], device="cuda", dtype=torch.int32))
                prep = native.prepare_assignment(ids, native.get_config(8))
                n = prep[2].item() // native.get_config(8)["BLOCK_SIZE_M"]
                owners.fill_(-1)
                owners[:n].copy_(prep[1][:n])
                flags.fill_(237)
                heavy.fill_(-777)
                cg.replay()
                cnt = ids.flatten().bincount(minlength=64)
                want_flags = (cnt[ids.flatten().long()] == 1) & bool(divert)
                expected = torch.where(
                    (owners >= 0) & (cnt[owners.clamp(0, 63).long()] == 1) & bool(divert),
                    -1,
                    owners,
                )
                assert torch.equal(heavy, expected)
                assert torch.equal(flags, want_flags.to(flags.dtype))
                rows.append(
                    {
                        "case": rec["case"],
                        "level": rec["level"],
                        "divert": divert,
                        "seed": seed,
                        "passed": True,
                    }
                )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    rows = run()
    with a.output.open("x") as f:
        json.dump(rows, f)
    print(len(rows), "poisoned changed-graph checks passed")
