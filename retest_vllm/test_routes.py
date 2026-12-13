"""Check the controlled edits, not just degree histograms."""

from collections import Counter
from itertools import combinations

from .route_controls import records


def test_generated_controls():
    for seed in range(20):
        observed = list(records(seed))
        assert len(observed) == 72
        matrix = {}
        for r in observed:
            family, case, level, ids = (r[k] for k in ("family", "case", "level", "ids"))
            matrix[family, case, level] = ids
            assert all(len(row) == len(set(row)) == 8 for row in ids)
            counts = Counter(e for row in ids for e in row)
            assert all(0 <= e < 64 for e in counts)
            tiles = sum((c + 15) // 16 for c in counts.values())
            if family == "overlap":
                assert len(set(ids[0]) & set(ids[1])) == level
                assert len(counts) == 16 - level
            elif family == "singletons":
                assert len(counts) == 32 and Counter(counts.values())[1] == level
                assert Counter(counts.values())[3] == level
            elif family == "matched_overlap":
                assert len(counts) == 26 and Counter(counts.values())[1] == level
                base = matrix[family, case, 0]
                assert set(counts) == {e for row in base for e in row}
                assert all(
                    len(set(ids[a]) & set(ids[b])) == len(set(base[a]) & set(base[b]))
                    for a, b in combinations(range(8), 2)
                )
            elif family == "cliff":
                assert len(ids) == 64 and len(counts) == 32 and tiles == 32 + level
            elif family == "cliff_control":
                assert len(ids) == 64 and len(counts) == 32
                assert tiles == 40 + (level if case == "cross" else 0)
                if level == 0 and case == "away":
                    assert ids == matrix[family, "cross", 0]
            elif case == "four_buckets":
                assert Counter(counts.values()) == {1: 16, 2: 8, 4: 4, 8: 2}
            if level > 0 and family in {"cliff", "cliff_control", "overlap", "singletons"}:
                prior = matrix[family, case, level - 1]
                assert sum(i != j for x, y in zip(prior, ids) for i, j in zip(x, y)) == 1
