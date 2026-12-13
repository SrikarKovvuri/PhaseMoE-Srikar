"""Device-only choice of the direct or grouped row mapping using the frozen overlap mask."""

import triton
import triton.language as tl

from router_generated_schedule import native


@triton.jit
def _prepare(IDS, SORTED, OWNERS, COUNT, BM: tl.constexpr, MASK: tl.constexpr):
    s = tl.arange(0, 16)
    eid = tl.load(IDS + s)
    same = eid[:, None] == eid[None, :]
    peer = tl.min(tl.where(same & ((s[:, None] // 8) != (s[None, :] // 8)), s[None, :], 16), 1)
    overlap = tl.sum(((s < 8) & (peer < 16)).to(tl.int32), 0)
    if (MASK >> overlap) & 1:
        owned = (s < 8) | (peer == 16)
        tile = tl.cumsum(owned.to(tl.int32), 0) - 1
        lanes = tl.arange(0, BM)
        rows = tl.where(
            lanes[None, :] == 0, s[:, None], tl.where(lanes[None, :] == 1, peer[:, None], 16)
        )
        tl.store(SORTED + tile[:, None] * BM + lanes[None, :], rows, mask=owned[:, None])
        tl.store(OWNERS + tile, eid, mask=owned)
        tl.store(COUNT, (16 - overlap) * BM)
    else:
        tl.store(OWNERS + s, eid)
        # Signed count selects the ordinary direct addressing in both GEMMs.
        tl.store(COUNT, -16 * BM)


def schedule(ids, cfg, mask):
    desc = native.allocate_assignment(ids, cfg)
    _prepare[(1,)](ids, *desc, cfg["BLOCK_SIZE_M"], mask)
    return desc
