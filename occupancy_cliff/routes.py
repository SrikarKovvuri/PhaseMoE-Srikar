"""Matched CPU routing and activation inputs for grouped row-tile boundary studies."""

import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "investigation"))
import bootstrap  # noqa: E402,F401

from phasemoe.routing import Routing  # noqa: E402

TOP_K = 8
EXPERTS = 64


def make_route(active_experts, rows_per_expert, seed, *, redistributed=False, crossing_pairs=None):
    """Generate nested balanced routes, optionally moving final-cycle slots to hotter experts.

    Each cycle uses all active experts once in a random order. It adds E/8
    tokens and one row per expert. Using the same seed at adjacent occupancies
    preserves all earlier tokens and the active weight footprint. Each crossing
    pair moves one assignment from one expert to another. Explicit crossing_pairs
    sets the number moved; redistributed=True alone moves E/2 as before.
    """
    if active_experts not in (8, 16, 32, 64) or rows_per_expert < 1:
        raise ValueError("Use 8, 16, 32 or 64 active experts and a positive rows_per_expert")
    max_pairs = active_experts // 2
    if crossing_pairs is None:
        crossing_pairs = max_pairs if redistributed else 0
    if type(crossing_pairs) is not int or not 0 <= crossing_pairs <= max_pairs:
        raise ValueError(f"crossing_pairs must be an integer between 0 and {max_pairs}")
    if crossing_pairs and (active_experts == TOP_K or rows_per_expert < 2):
        raise ValueError("Redistribution requires at least 16 experts and two rows per expert")

    rng = random.Random(seed)
    population = rng.sample(range(EXPERTS), active_experts)
    cycles = [rng.sample(population, active_experts) for _ in range(rows_per_expert)]
    ids = torch.tensor(cycles, dtype=torch.long).reshape(-1, TOP_K)
    if crossing_pairs:
        # These halves are disjoint top-8 sets in the last cycle. Matching
        # prefixes across the halves move exactly one slot per crossing pair.
        last_cycle = ids.view(-1)[-active_experts:]
        donor, recipient = last_cycle.chunk(2)
        donor[:crossing_pairs].copy_(recipient[:crossing_pairs])

    # Each token gets the top-8 probabilities of a 64-way synthetic softmax.
    # Attaching them in slot order to either ID layout holds weights fixed.
    # Drawing one fixed-size row at a time makes earlier inputs independent of T.
    weights_rng = torch.Generator().manual_seed(seed + 37)
    logits = torch.stack([torch.randn(EXPERTS, generator=weights_rng) for _ in range(len(ids))])
    weights = logits.softmax(dim=1).topk(TOP_K, dim=1).values
    return Routing(ids, weights, EXPERTS).validate()


def make_inputs(tokens, seed, hidden_size=2048, dtype=torch.bfloat16):
    """CPU activations with an exactly identical prefix at every larger T for the same seed."""
    if tokens < 1 or hidden_size < 1:
        raise ValueError("Use a positive token count and hidden size")
    generator = torch.Generator().manual_seed(seed + 73)
    rows = [torch.randn(hidden_size, generator=generator) for _ in range(tokens)]
    return torch.stack(rows).to(dtype=dtype)
