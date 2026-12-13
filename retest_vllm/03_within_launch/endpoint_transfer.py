"""Transfer the two archived public-block winners to both M16 and M17 on vLLM 0.35."""

import argparse
from functools import partial
from pathlib import Path
from statistics import median

import torch

from retest_vllm import common
from retest_vllm.route_controls import records
from router_generated_schedule import native
from router_generated_schedule.data import fp32_oracle
from router_generated_schedule.measure import errors, graph, paired

from .study import CONFIGS, runfile, synthetic


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_float32_matmul_precision("highest")
    w = common.load_weights(args.snapshot)
    configs = {
        "current_fixed": CONFIGS[0],
        "old_m16": dict(CONFIGS[1], GROUP_SIZE_M=8, num_stages=3),
        "old_m17": CONFIGS[3],
        "default": None,
    }
    with runfile(args.out / "endpoint_transfer.json.gz", "native endpoint tile transfer") as out:
        out["overrides"] = configs
        out["resolved_shipped"] = {str(t): native.get_config(t) for t in (64, 68)}
        out["pinned_runtime"] = native.provenance()
        for seed in range(5, 10):
            retained = []
            base = next(r for r in records(seed) if r["family"] == "cliff" and r["level"] == 0)
            experts = sorted({e for row in base["ids"] for e in row})
            extra = [experts[i : i + 8] for i in range(0, 32, 8)]
            fn, meta, checks = {}, {}, {}
            for occupancy, ids in ((16, base["ids"]), (17, base["ids"] + extra)):
                x, idx, pr, _, info = synthetic(dict(base, ids=ids), w, configs["current_fixed"])
                retained.append((x, idx, pr))
                golden = fp32_oracle(x, *w[:2], pr, idx)
                stock = native.experts(x, *w[:2], pr, idx)
                meta[str(occupancy)] = info
                for name, cfg in configs.items():
                    key = f"{occupancy}/{name}"
                    execute = partial(native.experts, x, *w[:2], pr, idx, cfg)
                    g, y = graph(execute)
                    y.fill_(float("nan"))
                    g.replay()
                    checks[key] = dict(
                        vs_default=errors(y, stock),
                        vs_fp32=errors(y, golden),
                        bitwise=torch.equal(y, stock),
                    )
                    fn[key] = g.replay
            assert all(torch.equal(a, b[:64]) for a, b in zip(*retained))
            timing = paired(fn, 24121 + seed, n=50, warm=4)
            values = timing["samples_us"]
            summaries = []
            for name, a, b in [(k, k, k) for k in configs] + [
                ("historical_per_shape", "old_m16", "old_m17")
            ]:
                for clock in ("event", "wall"):
                    lo, hi = values[f"16/{a}"][clock], values[f"17/{b}"][clock]
                    summaries.append(
                        dict(
                            policy=name,
                            clock=clock,
                            m16_us=median(lo),
                            m17_us=median(hi),
                            slowdown=median(upper / lower for lower, upper in zip(lo, hi)),
                            extra_us=median(upper - lower for lower, upper in zip(lo, hi)),
                        )
                    )
            out["rows"].append(
                dict(seed=seed, info=meta, checks=checks, timing=timing, comparisons=summaries)
            )
            print("endpoint transfer", seed, flush=True)


if __name__ == "__main__":
    main()
