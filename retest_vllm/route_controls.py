"""Deterministic top-8 diagnostic routes reconstructed from the experiment brief.

All families use only the Python standard library. Seeds permute expert labels,
token order and slots consistently across the interventions in each family.
"""

import argparse
import json
import random
from pathlib import Path


def rows(flat):
    return [flat[i : i + 8] for i in range(0, len(flat), 8)]


def matched_overlap(n):
    # For each module d,a,b,c, both representations contain all four tokens.
    # d meets each variable twice, and every variable pair meets exactly once.
    # Replacing a quadruple and three doubles by a singleton and three triples
    # preserves all 28 pair intersections, all expert IDs and every row length.
    columns = []
    variables = [(1, 6, 7), (2, 6, 7), (3, 6, 7), (4, 5, 0), (5, 0, 1), (2, 3, 4)]
    for d, (a, b, c) in enumerate(variables):
        if d < n:
            columns.extend([(d,), (d, a, b), (d, a, c), (d, b, c)])
        else:
            columns.extend([(d, a), (d, b), (d, c), (d, a, b, c)])
    columns.extend([(6, 7), (6, 7)])
    return [[e for e, active in enumerate(columns) if token in active] for token in range(8)]


def bucket_ids(counts):
    tokens = sum(counts) // 8
    result = [[] for _ in range(tokens)]
    cursor = 0
    for expert, count in enumerate(counts):
        for i in range(count):
            result[(cursor + i) % tokens].append(expert)
        cursor += count
    return result


def layouts():
    for overlap in range(9):
        yield (
            "overlap",
            "overlap",
            overlap,
            "",
            [list(range(8)), [i if i < overlap else i + 8 for i in range(8)]],
        )
    for n in range(17):
        flat = list(range(32)) * 2
        for i in range(n):
            flat[32 + i] = 16 + i
        yield "singletons", "singletons", n, "", rows(flat)
    for n in range(7):
        yield "matched_overlap", "matched_overlap", n, "", matched_overlap(n)
    for n in range(17):
        flat = list(range(32)) * 16
        for i in range(n):
            flat[-32 + i] = 16 + i
        yield "cliff", "cliff", n, "", rows(flat)
    for n in range(9):
        for edit in ("cross", "away"):
            flat = list(range(32)) * 16
            for i in range(8):
                flat[-64 + i] = flat[-96 + i] = 8 + i
            for i in range(n):
                donor, recipient = (16 + i, 24 + i) if edit == "cross" else (i, 8 + i)
                flat[-32 + donor] = recipient
            yield "cliff_control", edit, n, edit, rows(flat)
    for case, matrix in (
        ("single_token", [list(range(8))]),
        ("all_shared", [list(range(8)) for _ in range(8)]),
        ("disjoint", rows(list(range(64)))),
        ("four_buckets", bucket_ids([1] * 16 + [2] * 8 + [4] * 4 + [8] * 2)),
    ):
        yield "anchors", case, 0, "", matrix


def records(seed):
    for family, case, level, edit, matrix in layouts():
        rng = random.Random(f"phasemoe-v1:{seed}:{family}:{len(matrix)}")
        labels = rng.sample(range(64), 64)
        order = rng.sample(range(len(matrix)), len(matrix))
        ids = [[labels[matrix[t][j]] for j in rng.sample(range(8), 8)] for t in order]
        yield dict(seed=seed, family=family, case=case, level=level, edit=edit, ids=ids)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.seeds <= 0:
        p.error("--seeds must be positive")
    with args.output.open("w", encoding="utf-8", newline="\n") as f:
        for seed in range(args.seeds):
            for record in records(seed):
                f.write(json.dumps(record, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
