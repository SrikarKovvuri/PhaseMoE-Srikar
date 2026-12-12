"""Train production BF16 expert kernel settings on independent routing and activation seeds."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
import triton
from compare import (
    ROOT,
    Block,
    cfg_for,
    errors,
    graph,
    inputs,
    load,
    paired,
    route_for,
    runfile,
    weights,
)
from vllm_backend import PublishedExperts, format_weights, load_published


def catalog():
    dimensions = [
        (16, 32, 64, 1, 4),
        (64, 64, 32, 8, 4),
        (16, 64, 32, 1, 4),
        (16, 64, 64, 1, 4),
        (16, 128, 32, 1, 4),
        (16, 128, 64, 1, 4),
        (16, 128, 64, 1, 8),
        (32, 128, 32, 4, 4),
        (32, 128, 64, 4, 8),
    ]
    return [
        dict(BLOCK_SIZE_M=m, BLOCK_SIZE_N=n, BLOCK_SIZE_K=k, GROUP_SIZE_M=g, num_warps=w, SPLIT_K=1)
        for m, n, k, g, w in dimensions
    ]


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wheel", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--config-dir", type=Path, required=True)
    a = p.parse_args()
    module = load_published(a.wheel)
    baseline = load(ROOT / "block_study/raw/tune.json.gz")
    device = torch.cuda.get_device_name().replace(" ", "_")
    a.config_dir.mkdir(parents=True, exist_ok=True)
    frozen = a.config_dir / f"E=64,N=1024,device_name={device}.json"
    if frozen.exists():
        raise FileExistsError(frozen)
    sizes = (1, 8, 32, 128, 512)
    trials = {t: [] for t in sizes}
    configs = catalog()
    with runfile(a.output, "production BF16 vLLM grouped expert configuration sweep") as data:
        data["candidates"] = configs
        data["selection"] = (
            "lowest median relative-to-best graph-event median across two training seeds"
        )
        w = weights()
        prepared = format_weights(w)
        for seed in (101, 202):
            for t in sizes:
                x = inputs(t, seed)
                r = route_for(t, "random", seed).to("cuda")
                b = Block(x, w, r, cfg_for(baseline, t))
                expected = b.run().clone()
                plans = [
                    PublishedExperts(module, x, prepared, r, staged=False, config=cfg)
                    for cfg in configs
                ]
                funcs, checks = {}, []
                for i, plan in enumerate(plans):
                    plan.run()
                    check = errors(plan.out, expected)
                    if not check["passed"]:
                        raise ValueError((seed, t, i, check))
                    checks.append(check)
                    funcs[str(i)] = graph(plan.run)
                timing = paired(funcs, seed + t, n=9, warm=3)
                values = [
                    median(timing["samples_us"][str(i)]["event"]) for i in range(len(configs))
                ]
                trials[t].append([v / min(values) for v in values])
                data["rows"].append(dict(seed=seed, t=t, timing=timing, checks=checks))
                print("trained", seed, t, flush=True)
        winners = {
            t: min(range(len(configs)), key=lambda i: median(row[i] for row in trials[t]))
            for t in sizes
        }
        data["winner_indices"] = winners
        with frozen.open("x") as stream:
            json.dump(
                {
                    "triton_version": triton.__version__,
                    **{str(t): configs[i] for t, i in winners.items()},
                },
                stream,
                indent=2,
            )
            stream.write("\n")
        print(frozen, flush=True)


if __name__ == "__main__":
    main()
