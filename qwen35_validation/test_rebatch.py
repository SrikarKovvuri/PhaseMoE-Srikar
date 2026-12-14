import random

from qwen35_validation.rebatch import METHODS, groups


def test_same_assignments_and_ordered_objectives():
    rng = random.Random(20)
    ids = [rng.sample(range(256), k=8) for _ in range(40)]
    sim = [[float(i % 5 == j % 5) for j in range(40)] for i in range(40)]
    by = dict(groups(ids, sim, 13))
    assert tuple(by) == METHODS
    assert by == dict(groups(ids, sim, 13))
    for part in by.values():
        assert sorted(i for b in part for i in b["indices"]) == list(range(40))

    def total(key, field):
        return sum(b[field] for b in by[key])

    assert total("similar", "cosine") > total("random", "cosine") > total("diverse", "cosine")
    assert (
        total("high_overlap", "repeats")
        > total("random", "repeats")
        > total("low_overlap", "repeats")
    )
