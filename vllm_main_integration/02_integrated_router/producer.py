"""Factory-facing adapter for the historical BF16 router and optional native schedule outputs."""

import torch

from router_generated_schedule.native import allocate_assignment
from router_generated_schedule.producers import produce


def custom_routes(x, gate, cfg, tag, diagnostic=False):
    p = x.new_empty((len(x), 8), dtype=torch.float32)
    ids = x.new_empty((len(x), 8), dtype=torch.int32)
    integrated = tag.startswith("D")
    parallel = tag.endswith("parallel")
    logits = x.new_empty((len(x), 64)) if parallel or diagnostic else x
    schedule = allocate_assignment(ids, cfg) if integrated else None
    produce(
        "D" if integrated else "C",
        x,
        gate,
        logits,
        p,
        ids,
        *(schedule or ()),
        bm=cfg["BLOCK_SIZE_M"],
        parallel=parallel,
        diagnostic=diagnostic,
    )
    return logits, p, ids, schedule
