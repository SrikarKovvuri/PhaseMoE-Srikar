# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _align_64(
    ids, sorted_ids, owners, padded, N: tl.constexpr, BM: tl.constexpr,
    CAP: tl.constexpr, TILES: tl.constexpr,
):
    # Include the original slot in the key so equal expert IDs retain slot order.
    lane = tl.arange(0, 64)
    expert = tl.load(ids + lane, lane < N, other=64)
    valid = (expert >= 0) & (expert < 64)
    key = tl.sort(tl.where(valid, expert * 64 + lane, 4096), descending=False)
    sorted_expert = key // 64
    counts = tl.histogram(tl.where(valid, expert, 64), 64)
    blocks = tl.cdiv(counts, BM)
    first = tl.cumsum(blocks) - blocks
    prefix = tl.cumsum(counts) - counts
    safe = tl.minimum(sorted_expert, 63)
    rank = lane - tl.gather(prefix, safe, 0)
    tile = tl.gather(first, safe, 0) + rank // BM

    row = tl.arange(0, triton.next_power_of_2(CAP))
    owner = tl.arange(0, triton.next_power_of_2(TILES))
    tl.store(sorted_ids + row, N, row < CAP)
    tl.store(owners + owner, -1, owner < TILES)
    tl.debug_barrier()
    tl.store(sorted_ids + tile * BM + rank % BM, key % 64, key < 4096)
    tl.store(owners + tile, sorted_expert, (key < 4096) & (rank % BM == 0))
    tl.store(padded, tl.sum(blocks, 0) * BM)


def small_align(ids, block_size, sorted_ids, owners, padded):
    _align_64[(1,)](
        ids, sorted_ids, owners, padded, ids.numel(), block_size,
        sorted_ids.numel(), owners.numel(), num_warps=4,
    )


def supports_small_align(ids, block_size, num_experts, expert_map, scatter, ignore_invalid):
    return (
        num_experts == 64 and ids.ndim == 2 and ids.shape[1] == 8
        and 0 < ids.shape[0] <= 8 and block_size in (16, 32)
        and expert_map is None and scatter is None and not ignore_invalid
        and ids.dtype == torch.int32 and ids.is_contiguous() and ids.is_cuda
        and torch.version.hip is None and torch.cuda.get_device_capability(ids.device) == (8, 9)
    )
