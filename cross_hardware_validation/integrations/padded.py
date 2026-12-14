"""Keep the production device-side graph padding mask on the T2 parallel router."""

from vllm.triton_utils import tl, triton

from router_generated_schedule.native import allocate_assignment
from router_generated_schedule.producers import _parallel_project, _select, _write


@triton.jit
def _masked_route(
    Logits,
    Weights,
    Ids,
    Padding,
    Sorted,
    Owners,
    Padded,
    BM: tl.constexpr,
    CAP: tl.constexpr,
    NCAP: tl.constexpr,
):
    token = tl.arange(0, 16)
    e = tl.arange(0, 64)
    valid = (token < 2) & ~tl.load(Padding + token, token < 2, True)
    logits = tl.load(Logits + token[:, None] * 64 + e[None, :], valid[:, None], 0)
    slots = _select(logits, Weights, Ids, 2, 16)
    tl.debug_barrier()
    pos = token[:, None] * 8 + tl.arange(0, 8)[None, :]
    masked = (token < 2) & ~valid
    tl.store(Ids + pos, -1, masked[:, None])
    tl.store(Weights + pos, 0.0, masked[:, None])
    # As in the ordinary standalone builder, no padded row enters a live tile.
    slots = tl.where(valid[:, None], slots, 0)
    _write(slots, Sorted, Owners, Padded, Ids, 2, BM, 16, CAP, NCAP, 16, 16, 1)


def integrated(x, gate, config, mask):
    import torch

    if mask is None:
        from vllm_main_integration.benchmarks.variants import custom_routes

        return custom_routes(x, gate, config, "D_parallel")
    logits = x.new_empty((2, 64))
    probs = x.new_empty((2, 8), dtype=torch.float32)
    ids = x.new_empty((2, 8), dtype=torch.int32)
    schedule = allocate_assignment(ids, config)
    cap = schedule[0].numel()
    _parallel_project[(4,)](x, gate, logits, 2, 64, num_warps=4)
    _masked_route[(1,)](
        logits,
        probs,
        ids,
        mask,
        *schedule,
        config["BLOCK_SIZE_M"],
        cap,
        triton.next_power_of_2(cap),
        num_warps=4,
    )
    return logits, probs, ids, schedule
