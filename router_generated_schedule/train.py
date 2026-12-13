"""Fair complete-call tuning on separate prefill and decode inputs."""

import hashlib
import json
from statistics import mean, median

from . import native
from .arms import Arm, methods
from .data import fingerprint, load_x
from .measure import graph, info, paired, runfile


def catalog(t):
    base = native.get_config(t)
    choices = [base]
    for m, n, k in (
        (16, 32, 64),
        (16, 64, 32),
        (16, 64, 64),
        (16, 128, 32),
        (32, 64, 32),
        (16, 128, 64),
    ):
        cfg = dict(
            base,
            BLOCK_SIZE_M=m,
            BLOCK_SIZE_N=n,
            BLOCK_SIZE_K=k,
            GROUP_SIZE_M=1,
            num_warps=4,
            num_stages=2,
        )
        if cfg not in choices:
            choices.append(cfg)
    return choices


def train(args, weights, reader):
    with runfile(args.output, "router schedule training") as data:
        info(data, args)
        choices, scores = {}, {}
        for t in args.sizes:
            choices[t] = catalog(t)
            for group in (0, 1):
                kind = ("prefill", "decode")[group]
                x = load_x(kind, t, group)
                for method in methods(t):
                    graphs = {}
                    for i, cfg in enumerate(choices[t]):
                        arm = Arm(x, *weights, method, cfg, reader)
                        g, _ = graph(arm.full)
                        graphs[str(i)] = g.replay
                    timing = paired(graphs, 172 * group + t, n=args.rounds, warm=3)
                    levels = [
                        median(timing["samples_us"][str(i)]["event"]) for i in range(len(graphs))
                    ]
                    scores.setdefault((t, method), []).append([v / min(levels) for v in levels])
                    data["rows"].append(
                        dict(
                            t=t,
                            group=group,
                            kind=kind,
                            method=method,
                            timing=timing,
                            x_sha256=fingerprint(x),
                        )
                    )
                    del graphs, g, arm
                print("trained", group, t, flush=True)
        winners = {
            str(t): {
                m: choices[t][
                    min(range(len(choices[t])), key=lambda i: mean(r[i] for r in scores[t, m]))
                ]
                for m in methods(t)
            }
            for t in args.sizes
        }
        data.update(catalog=choices, winners=winners)
    with args.frozen.open("x", encoding="utf-8") as out:
        json.dump(
            dict(
                training_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
                train_groups=[0, 1],
                choices=winners,
            ),
            out,
            indent=2,
        )
        out.write("\n")
