"""T8-only 64-slot diagnostic. Warp ballot over 2 x 32 router slots.

All lanes execute both votes before a uniform CTA exit. Each warp duplicates the
test, with no cross-warp reduction or intermediate descriptor. Requires valid
top-8 without repeated experts in a row, and no masked or padded inputs.
"""

PREFIX = '''    tl.static_assert(naive_block_assignment)
    tl.static_assert(not C_IS_SORTED)
    tl.static_assert(BLOCK_SIZE_M >= 8)
    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    lo, hi, leader = tl.inline_asm_elementwise(
        asm="""
        {
            .reg .b32 lane, v0, v1, low, high, reversed, first;
            .reg .b64 address;
            .reg .pred a, b, empty;
            mov.u32 lane, %laneid;
            mul.wide.u32 address, lane, 4;
            add.u64 address, address, $3;
            ld.global.u32 v0, [address];
            ld.global.u32 v1, [address+128];
            setp.eq.u32 a, v0, $4;
            setp.eq.u32 b, v1, $4;
            vote.sync.ballot.b32 low, a, 0xffffffff;
            vote.sync.ballot.b32 high, b, 0xffffffff;
            setp.eq.u32 empty, low, 0;
            selp.b32 first, high, low, empty;
            brev.b32 reversed, first;
            clz.b32 first, reversed;
            @empty add.u32 first, first, 32;
            mov.b32 $0, low;
            mov.b32 $1, high;
            mov.b32 $2, first;
        }
        """, constraints="=r,=r,=r,l,r",
        args=[expert_ids_ptr.to(tl.uint64),off_experts.to(tl.uint32)],
        dtype=(tl.uint32,tl.uint32,tl.int32), is_pure=False, pack=1,
    )
    if pid_m != leader:
        return
    start = ((offs % 4)*8).to(tl.uint32)
    row = (tl.where(offs < 4, lo, hi) >> start) & 255
    bit = tl.inline_asm_elementwise(
        asm="{ .reg .b32 rev; brev.b32 rev, $1; clz.b32 $0, rev; }",
        constraints="=r,r", args=[row], dtype=tl.uint32, is_pure=True, pack=1,
    )
    offs_token = tl.where((offs < 8) & (row != 0), offs * 8 + bit, 64).to(tl.int64)
    offs_token_id = pid_m * BLOCK_SIZE_M + offs
    token_mask = offs_token < 64
'''
