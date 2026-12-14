"""One row lane per token, retaining the original assignment destination."""


def prefix(tokens):
    if tokens not in (4, 8):
        raise ValueError("The generalized reader is specialized for four or eight rows")
    # A token chooses each expert at most once. The reduction over its eight
    # slots therefore yields either the unique flattened address or a sentinel.
    # Holes cost no extra tensor-core tile when T <= BM. Avoid a prefix scan.
    return f"""    tl.static_assert(naive_block_assignment)
    tl.static_assert(not C_IS_SORTED)
    tl.static_assert(BLOCK_SIZE_M >= {tokens})
    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    slots = tl.arange(0, {tokens})[:, None] * 8 + tl.arange(0, 8)[None, :]
    same = tl.load(expert_ids_ptr + slots) == off_experts
    by_token = tl.min(tl.where(same, slots, {8 * tokens}), 1)
    if pid_m != tl.min(by_token, 0):
        return
    address = tl.gather(by_token, (offs % {tokens}).to(tl.int32), 0)
    offs_token = tl.where(offs < {tokens}, address, {8 * tokens}).to(tl.int64)
    offs_token_id = pid_m * BLOCK_SIZE_M + offs
    token_mask = offs_token < {8 * tokens}
"""
