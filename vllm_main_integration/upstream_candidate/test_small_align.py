# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib
from unittest.mock import patch

import pytest
import torch

pytest.importorskip("vllm")

align = importlib.import_module("vllm.model_executor.layers.fused_moe.moe_align_block_size")
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability() != (8, 9),
    reason="The small int32 alignment fast path is gated to CUDA SM89",
)


def stock(ids, bm, **kwargs):
    with patch.object(align, "supports_small_align", return_value=False):
        return align.moe_align_block_size(ids, bm, 64, **kwargs)


@pytest.mark.parametrize("tokens", [1, 2, 8])
@pytest.mark.parametrize("bm", [16, 32])
def test_small_align_graph_replay(tokens, bm):
    ids = torch.arange(tokens * 8, device="cuda", dtype=torch.int32).reshape(tokens, 8)
    assert align.supports_small_align(ids, bm, 64, None, None, False)
    align.moe_align_block_size(ids, bm, 64)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = align.moe_align_block_size(ids, bm, 64)

    for replacement in (ids.clone(), torch.zeros_like(ids), torch.full_like(ids, -1)):
        ids.copy_(replacement)
        for buffer in result:
            buffer.fill_(-8989)
        graph.replay()
        expected = stock(ids, bm)
        for actual, reference in zip(result, expected):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)


@pytest.mark.parametrize("tokens,scatter", [(9, False), (2, True)])
def test_small_align_falls_back(tokens, scatter):
    ids = torch.arange(tokens * 8, device="cuda", dtype=torch.int32).reshape(tokens, 8) % 64
    with patch.object(align, "small_align", side_effect=AssertionError("unexpected fast path")):
        result = align.moe_align_block_size(ids, 16, 64, return_scatter_idx=scatter)
    for actual, reference in zip(result, stock(ids, 16, return_scatter_idx=scatter)):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
