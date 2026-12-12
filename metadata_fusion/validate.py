"""Independent stable CPU construction and exact historical comparison."""

import torch
from phasemoe.routing import Routing
from phasemoe.triton_backend import KernelConfig
from phasemoe.triton_backend import prepare as original_prepare


def patterns(t, seed):
    rng = torch.Generator().manual_seed(seed)
    uniform = torch.rand(t, 64, generator=rng).topk(8).indices
    heavy = torch.tensor([63, 0, 15, 8, 23, 42, 31, 2]).expand(t, 8).contiguous()
    balanced = torch.arange(t * 8).reshape(t, 8) % 64
    return [uniform, heavy, balanced, uniform.roll(1, 1)]


def expected(ids, bm):
    rows = ids.flatten().tolist()
    indices = sorted(range(len(rows)), key=rows.__getitem__)
    inv = [0] * len(rows)
    for pos, index in enumerate(indices):
        inv[index] = pos
    counts = [rows.count(e) for e in range(64)]
    offsets, ends = [0], []
    tiles = 0
    for n in counts:
        offsets.append(offsets[-1] + n)
        tiles += (n + bm - 1) // bm
        ends.append(tiles)
    return indices, inv, counts, offsets, ends


def tensors(data):
    meta, ends = data
    return meta.assignment_ids, meta.inverse, meta.counts, meta.offsets, ends


def validate(ids, bm, data):
    reference = expected(ids.cpu(), bm)
    route = Routing(ids, torch.ones_like(ids, dtype=torch.float32), 64)
    production = original_prepare(route, KernelConfig(block_m=bm))
    for output, values, original in zip(tensors(data), reference, tensors(production)):
        assert output.tolist() == values
        assert torch.equal(output, original)
    m, _ = data
    assert m.offsets[0] == 0 and m.offsets[-1] == ids.numel()
    assert m.counts.sum() == ids.numel()
    assert torch.equal(m.inverse[m.assignment_ids], torch.arange(ids.numel(), device=ids.device))
