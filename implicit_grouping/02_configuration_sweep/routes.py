"""Deterministic CPU route targets for the local implicit-grouping experiments."""

import random
from collections import Counter

from retest_vllm.route_controls import records

FAMILIES = ("disjoint", "uniform", "moderate", "strong", "identical", "skewed")


def families(experts, tokens, k=8):
    """A disjoint control exists only when each assignment can get its own expert."""
    if not 0 < k <= experts or tokens <= 0:
        raise ValueError("Require positive tokens and 0 < k <= experts")
    return FAMILIES if tokens * k <= experts else FAMILIES[1:]


def routes(experts, tokens, family, seed, k=8):
    """Return ordered IDs. Pass different seeds for development and confirmation.

    Moderate and strong share a quarter and three quarters of each row respectively.
    Remaining slots cycle through the other experts, wrapping only when necessary.
    Skewed uses the baseline's normal scores with a linear popularity bias.
    """
    feasible = families(experts, tokens, k)
    if family.startswith("overlap_"):
        shared = int(family.removeprefix("overlap_"))
        if tokens != 2 or not 0 <= shared <= k or experts < 2 * k - shared:
            raise ValueError("Infeasible two-token overlap")
        if experts == 64 and k == 8:
            # Preserve the exact original paired label and slot permutations.
            return next(
                row["ids"]
                for row in records(seed)
                if row["family"] == "overlap" and row["level"] == shared
            )
    elif family in feasible:
        shared = {"moderate": k // 4, "strong": 3 * k // 4, "identical": k}.get(family, 0)
    else:
        raise ValueError(f"Unknown or infeasible route family {family!r}")

    rng = random.Random(f"phasemoe-implicit:{seed}:{experts}:{tokens}:{k}")
    labels = rng.sample(range(experts), experts)
    if family == "uniform":
        return [rng.sample(labels, k) for _ in range(tokens)]
    if family == "skewed":
        rows = []
        for _ in range(tokens):
            scores = [rng.gauss(0, 1) - 8 * rank / experts for rank in range(experts)]
            best = sorted(range(experts), key=scores.__getitem__, reverse=True)[:k]
            rows.append([labels[i] for i in best])
        return rows

    rows = []
    for t in rng.sample(range(tokens), tokens):
        start = t * (k - shared)
        tail = [labels[shared + (start + j) % (experts - shared)] for j in range(k - shared)]
        rows.append(rng.sample(labels[:shared] + tail, k))
    return rows


def occupancy(ids, experts, bm=16):
    """Count logical M tiles and unused rows. Histogram index j means j assignments."""
    if len(ids) == 0 or len(ids[0]) == 0 or bm <= 0:
        raise ValueError("Require a nonempty route matrix and a positive block size")
    loads = [0] * experts
    for row in ids:
        if len(row) != len(ids[0]) or len(set(row)) != len(row):
            raise ValueError("Each token must have the same number of distinct experts")
        for expert in row:
            if not 0 <= expert < experts:
                raise ValueError("Invalid expert ID")
            loads[expert] += 1
    hist = Counter(loads)
    active = experts - hist[0]
    assignments = sum(loads)
    tiles = sum((count + bm - 1) // bm for count in loads)
    return dict(
        active=active,
        assignments=assignments,
        duplicates=assignments - active,
        loads=loads,
        histogram=[hist[i] for i in range(max(loads) + 1)],
        tiles=tiles,
        direct_tiles=assignments,
        padding=tiles * bm - assignments,
        direct_padding=assignments * (bm - 1),
        pad_fraction=1 - assignments / (tiles * bm),
    )


def expected_reduction(experts, tokens, k=8):
    """Uniform logical M-tile reduction when all rows of one expert fit a tile."""
    families(experts, tokens, k)
    expected_active = experts * (1 - (1 - k / experts) ** tokens)
    return 1 - expected_active / (tokens * k)
