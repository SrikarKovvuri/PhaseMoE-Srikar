"""Exact metadata equivalence across reuse and graph capture."""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "investigation"))
import bootstrap  # noqa: E402,F401

from metadata_fusion.validate import patterns, tensors, validate  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("tokens", [0, 1, 3, 8, 17, 64, 79, 257, 2048])
@pytest.mark.parametrize("bm", [16, 32])
def test_reused_metadata_exact_on_changed_graph_inputs(tokens, bm):
    from metadata_fusion.fused import candidate_modes, prepare

    ids = torch.empty(tokens, 8, device="cuda", dtype=torch.int64)
    examples = patterns(tokens, 17)
    for mode in candidate_modes(tokens * 8):
        data, call = prepare(ids, bm, mode)
        ids.copy_(examples[0])
        call()
        validate(ids, bm, data)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call()
        for other in examples[1:]:
            ids.copy_(other)
            for output in tensors(data):
                output.fill_(-77)
            graph.replay()
            validate(ids, bm, data)
