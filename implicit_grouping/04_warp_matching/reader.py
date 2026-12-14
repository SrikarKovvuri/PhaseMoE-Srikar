"""An SM89 probe. Execute a full-warp match before any divergent control flow."""


def prefix(t):
    if t not in (2, 4):
        raise ValueError("One 32-lane warp covers only top-8 T2/T4")
    # Every warp reads the same 16 or 32 entries. At T2 upper lanes use
    # in-bounds addresses and a negative key, so they cannot match valid IDs.
    # The shuffle broadcasts the mask belonging to this CTA's candidate slot.
    return f'''    tl.static_assert(naive_block_assignment)
    tl.static_assert(not C_IS_SORTED)
    tl.static_assert(BLOCK_SIZE_M >= {t})
    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    peers, leader, count = tl.inline_asm_elementwise(
        asm="""
        {{
            .reg .b32 lane, slot, key, masks, members, reversed;
            .reg .b64 address;
            .reg .pred valid;
            mov.u32 lane, %laneid;
            and.b32 slot, lane, {8 * t - 1};
            mul.wide.u32 address, slot, 4;
            add.u64 address, address, $3;
            ld.global.u32 key, [address];
            setp.lt.u32 valid, lane, {8 * t};
            selp.b32 key, key, -1, valid;
            match.any.sync.b32 masks, key, 0xffffffff;
            shfl.sync.idx.b32 members, masks, $4, 31, 0xffffffff;
            brev.b32 reversed, members;
            clz.b32 $1, reversed;
            popc.b32 $2, members;
            mov.b32 $0, members;
        }}
        """,
        constraints="=r,=r,=r,l,r",
        args=[expert_ids_ptr.to(tl.uint64), pid_m.to(tl.int32)],
        dtype=(tl.uint32, tl.int32, tl.int32), is_pure=False, pack=1,
    )
    if pid_m != leader:
        return
    if count == 1:
        offs_token = tl.where(offs == 0, pid_m, {8 * t}).to(tl.int64)
    else:
        start = ((offs % {t}) * 8).to(tl.uint32)
        row = (peers >> start) & 255
        bit = tl.inline_asm_elementwise(
            asm="{{ .reg .b32 rev; brev.b32 rev, $1; clz.b32 $0, rev; }}",
            constraints="=r,r", args=[row], dtype=tl.uint32, is_pure=True, pack=1,
        )
        offs_token = tl.where((offs < {t}) & (row != 0), start + bit, {8 * t}).to(tl.int64)
    offs_token_id = pid_m * BLOCK_SIZE_M + offs
    token_mask = offs_token < {8 * t}
'''
