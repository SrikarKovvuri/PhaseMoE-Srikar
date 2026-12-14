"""Use the original two-token row prefix against the verified main source."""

from functools import cache
from importlib import import_module

import torch

from vllm_main_integration.benchmarks.variants import OPS

build_owner = import_module("retest_vllm.01_direct_grouped.owner").build_owner


@cache
def reader(t, warp=False):
    if warp:
        prefix = import_module("implicit_grouping.04_warp_matching.reader").prefix
        return build_owner(op=OPS, row_addressing=prefix(t))
    if t == 2:
        return build_owner(op=OPS)
    prefix = import_module("implicit_grouping.03_generalized_owner.reader").prefix
    return build_owner(op=OPS, row_addressing=prefix(t))


def supported(ids, cfg, experts, expert_map, *, native_unique, **kw):
    # native_unique is a caller contract for the pinned softmax top-k router.
    # Arbitrary supplied IDs (possibly negative, duplicated or local) are ineligible.
    return (
        native_unique
        and ids.ndim == 2
        and ids.shape[1] == 8
        and ids.shape[0] in (2, 4, 8)
        and experts in (64, 128, 256)
        and ids.shape[0] <= cfg["BLOCK_SIZE_M"]
        and cfg["BLOCK_SIZE_M"] in (16, 32)
        and ids.is_cuda
        and ids.dtype == torch.int32
        and ids.is_contiguous()
        and expert_map is None
        and not any(kw.values())
    )
