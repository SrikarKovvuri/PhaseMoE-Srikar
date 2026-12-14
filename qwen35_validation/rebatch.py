"""Partition each group of 40 requests exactly once, without re-routing them."""

import math
import random
from collections import Counter
from itertools import combinations

METHODS = ("random", "similar", "diverse", "high_overlap", "low_overlap")


def similarity(prompts, embeddings):
    """IDF-weighted average of pretrained token embeddings, centered by cohort."""
    import torch
    import torch.nn.functional as F

    frequencies = Counter(i for seq in prompts for i in set(seq))
    vectors = []
    for seq in prompts:
        w = torch.tensor([math.log((len(prompts) + 1) / (frequencies[i] + 1)) for i in seq])
        if w.sum() <= 0:
            raise ValueError("No informative tokens")
        vectors.append((embeddings[seq].float() * w[:, None]).sum(0) / w.sum())
    features = torch.stack(vectors)
    features = F.normalize(features - features.mean(0), dim=1)
    return (features @ features.T).tolist()


def groups(ids, cosine, seed):
    """All methods start with the same seeded shuffle. Refine by pairwise swaps."""
    assert len(ids) == len(cosine) == 40
    assert all(len(set(row)) == len(row) == 8 for row in ids)
    initial = list(range(40))
    random.Random(seed).shuffle(initial)
    base = [initial[i : i + 8] for i in range(0, 40, 8)]

    def score(batch, route):
        if route:
            return 64 - len({e for j in batch for e in ids[j]})
        return sum(cosine[i][j] for i, j in combinations(batch, 2)) / 28

    for method in METHODS:
        route = method.endswith("overlap")
        sign = -1 if method in ("diverse", "low_overlap") else 1
        result = [list(b) for b in base]
        # Fixed number of passes. No timing information enters the objective.
        for _ in range(0 if method == "random" else 8):
            improved = False
            for a, b in combinations(result, 2):
                previous = score(a, route) + score(b, route)
                for i in range(8):
                    for j in range(8):
                        a[i], b[j] = b[j], a[i]
                        value = score(a, route) + score(b, route)
                        if sign * (value - previous) > 1e-8:
                            previous = value
                            improved = True
                        else:
                            a[i], b[j] = b[j], a[i]
            if not improved:
                break
        assert sorted(i for b in result for i in b) == list(range(40))
        yield (
            method,
            [dict(indices=b, cosine=score(b, False), repeats=score(b, True)) for b in result],
        )
