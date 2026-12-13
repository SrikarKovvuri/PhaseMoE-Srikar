"""Independent NumPy checks for the published native grouped and T=8 compact wire formats."""

import numpy as np


def reference_words(ids):
    """One unsigned 32-bit record per expert, with one low-to-high nibble per token."""
    ids = checked_ids(ids)
    if ids.shape != (8, 8):
        raise ValueError("The compact experiment uses exactly eight tokens and eight slots")
    words = np.zeros(64, dtype=np.uint32)
    for t, row in enumerate(ids):
        for slot, expert in enumerate(row):
            words[expert] |= np.uint32((slot + 1) << (4 * t))
    return words


def checked_ids(ids):
    ids = np.asarray(ids)
    if ids.ndim != 2 or ids.shape[1] != 8 or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("Expected a [T,8] integer route")
    if np.any((ids < 0) | (ids >= 64)) or any(len(set(row)) != 8 for row in ids):
        raise ValueError("Invalid expert IDs or repeated expert within a token")
    return ids


def check_words(ids, words):
    words = np.asarray(words)
    if words.dtype not in (np.int32, np.uint32):
        raise AssertionError("Packed words must be 32-bit integers")
    np.testing.assert_array_equal(words.view(np.uint32), reference_words(ids))
    return True


def reference_grouped(ids, bm):
    ids = checked_ids(ids)
    if bm <= 0:
        raise ValueError("Positive tile height required")
    rows, owners = [], []
    for expert in range(64):
        assignments = np.flatnonzero(ids.reshape(-1) == expert).tolist()
        if assignments:
            tiles = (len(assignments) + bm - 1) // bm
            rows.extend(assignments + [ids.size] * (tiles * bm - len(assignments)))
            owners.extend([expert] * tiles)
    return np.asarray(rows, dtype=np.int32), np.asarray(owners, dtype=np.int32), len(rows)


def check_grouped(ids, sorted_ids, owners, padded, bm):
    """Verify padding, expert ownership and coverage, allowing native row permutations."""
    ids = checked_ids(ids)
    actual = np.asarray(sorted_ids).ravel()
    tile_owner = np.asarray(owners).ravel()
    count = int(np.asarray(padded).item())
    _, expected_owners, needed = reference_grouped(ids, bm)
    if count != needed or count > len(actual) or count // bm > len(tile_owner):
        raise AssertionError("Incorrect padded length or insufficient capacity")
    active_owners = tile_owner[: count // bm]
    valid = actual[:count] != ids.size
    slots = actual[:count][valid]
    np.testing.assert_array_equal(np.sort(slots), np.arange(ids.size))
    np.testing.assert_array_equal(active_owners.repeat(bm)[valid], ids.ravel()[slots])
    np.testing.assert_array_equal(np.sort(active_owners), np.sort(expected_owners))
    return True


def self_test():
    generator = np.random.default_rng(17)
    skewed = np.column_stack((np.zeros(8, dtype=int), 1 + np.arange(56).reshape(8, 7)))
    for ids in (
        np.tile(np.arange(8), (8, 1)),
        np.arange(64).reshape(8, 8),
        skewed,
        np.stack([generator.choice(64, 8, replace=False) for _ in range(8)]),
    ):
        words = reference_words(ids)
        check_words(ids, words.view(np.int32))
        wrong_words = words.copy()
        wrong_words[-1] ^= np.uint32(1)
        with np.testing.assert_raises(AssertionError):
            check_words(ids, wrong_words)
        for bm in (4, 16, 32):
            rows, owners, n = reference_grouped(ids, bm)
            check_grouped(ids, rows, owners, n, bm)
            bad = rows.copy()
            bad[0] = ids.size
            with np.testing.assert_raises(AssertionError):
                check_grouped(ids, bad, owners, n, bm)
            bad_owners = owners.copy()
            bad_owners[0] = (bad_owners[0] + 1) % 64
            with np.testing.assert_raises(AssertionError):
                check_grouped(ids, rows, bad_owners, n, bm)
    assert reference_words(np.tile(np.arange(8), (8, 1)))[7] == 0x88888888
    print("Grouped and T8 packed NumPy self-tests passed")


if __name__ == "__main__":
    self_test()
