"""Controlled active-expert and tile-boundary experiments on the unchanged grouped kernels."""

import argparse
import random
from collections import Counter
from pathlib import Path

import torch
from block_runtime import TILES, Block, inputs, weights
from method import graph, paired, runfile
from phasemoe.triton_backend import moe_triton

from phasemoe.routing import Routing


def make(e, m, kind, seed):
    a = e * m
    t = a // 8
    rng = random.Random(seed)
    counts = [m] * e
    # Redistribute assignments at constant E and A without exceeding one selection per token.
    moves = a // 2 if kind == "skewed" else (a // 3 if kind == "random" else 0)
    for _ in range(moves):
        cold = rng.randrange(e)
        hot = rng.randrange(max(1, e // 4) if kind == "skewed" else e)
        if cold != hot and counts[cold] > 1 and counts[hot] < t:
            counts[cold] -= 1
            counts[hot] += 1
    tokens = [[] for _ in range(t)]
    cursor = 0
    ids = rng.sample(range(64), e)
    for expert, count in zip(ids, counts):
        for j in range(count):
            tokens[(cursor + j) % t].append(expert)
        cursor += count
    for row in tokens:
        rng.shuffle(row)
    ids = torch.tensor(tokens)
    probs = torch.randn(t, 64, generator=torch.Generator().manual_seed(seed)).softmax(-1)
    return Routing(ids, probs.gather(1, ids), 64).validate(), counts


def cases():
    # Full balanced Cartesian grid with neighbors at both block boundaries.
    grid = {
        (e, m, "balanced")
        for e in (8, 16, 24, 32, 48, 64)
        for m in (1, 2, 4, 8, 15, 16, 17, 31, 32, 33, 64)
    }
    for e in (8, 16, 24, 32, 48, 64):
        for kind in ("balanced", "skewed", "random"):
            grid.add((e, 384 // e, kind))
            for m in (2, 16, 32):
                grid.add((e, m, kind))
    return sorted(grid)


def theory(e, m, counts, cfg):
    a = e * m
    bm = cfg.block_m
    useful = sum((n + bm - 1) // bm for n in counts)
    cap = (a + bm - 1) // bm + 63
    # Nominal useful payload. Tile rereads count at the algorithm level, not DRAM.
    scopes = {}
    for label, nmat in (("gate", 2), ("down", 1), ("total", 3)):
        unique = e * 4 * 2**20 * nmat
        tiled = useful * 4 * 2**20 * nmat
        flops = 2 * a * 1024 * 2048 * nmat
        activation_bytes = (
            a
            * 2
            * (
                {"gate": 2048 + 1024, "down": 1024 + 2048, "total": 2048 + 2 * 1024 + 2 * 2048}[
                    label
                ]
            )
        )
        if label == "total":
            activation_bytes += (a // 8) * 2048 * 2
        scopes[label] = {
            "unique_weight_bytes": unique,
            "logical_weight_bytes": tiled,
            "useful_flops": flops,
            "logical_payload_bytes": tiled + activation_bytes,
            "logical_flops_per_byte": flops / (tiled + activation_bytes),
        }
    return dict(
        scopes=scopes,
        useful_row_tiles=useful,
        launched_row_tiles=cap,
        useful_grid_fraction=useful / cap,
        excess_row_tiles=cap - useful,
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("block_study/raw/scaling.json.gz"))
    args = parser.parse_args()
    with runfile(args.output, "controlled scaling") as d:
        w = weights()
        cfg = TILES[1]  # Fixed BM16/BN64/BK64, removing per-shape tuning as a confound.
        for seed in (0, 11, 22):
            grid = cases()
            random.Random(seed).shuffle(grid)
            for e, m, kind in grid:
                cpu, counts = make(e, m, kind, seed)
                t = cpu.num_tokens
                x, r = inputs(t, seed), cpu.to("cuda")
                b = Block(x, w, r, cfg)
                b.run()
                reference = moe_triton(x, w, r, config=cfg, strategy="grouped")
                if not torch.equal(reference, b.out):
                    raise RuntimeError((e, m, kind))
                fns = {"gate": b.gate, "down": b.down, "total": b.run}
                fns.update({"graph_" + k: graph(fn) for k, fn in list(fns.items())})
                timing = paired(fns, seed + e + m, n=7, warm=2)
                d["rows"].append(
                    {
                        "seed": seed,
                        "e": e,
                        "mean_m": m,
                        "kind": kind,
                        "t": t,
                        "counts": counts,
                        "histogram": dict(Counter(counts)),
                        "bitwise_grouped": True,
                        **theory(e, m, counts, cfg),
                        "timing": timing,
                    }
                )
            print("scaling seed", seed, len(grid), "cases", flush=True)


if __name__ == "__main__":
    main()
