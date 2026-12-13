import pytest
import torch

from occupancy_cliff.routes import make_inputs, make_route


@pytest.mark.parametrize("experts", [8, 16, 32, 64])
@pytest.mark.parametrize("seed", [0, 11, 22])
def test_nested_route_and_activation_prefix(experts, seed):
    full = make_route(experts, 18, seed)
    all_x = make_inputs(full.num_tokens, seed, hidden_size=37)
    for m in (15, 16, 17, 18):
        r = make_route(experts, m, seed)
        t = experts * m // 8
        assert r.expert_ids.shape == (t, 8)
        counts = torch.bincount(r.expert_ids.flatten(), minlength=64)
        assert counts.count_nonzero() == experts
        assert torch.all(counts[counts > 0] == m)
        assert torch.equal(full.expert_ids[:t], r.expert_ids)
        assert torch.equal(full.weights[:t], r.weights)
        assert torch.equal(all_x[:t], make_inputs(t, seed, hidden_size=37))


@pytest.mark.parametrize("seed", [0, 11, 22])
def test_boundary_at_fixed_work_and_active_footprint(seed):
    even = make_route(32, 16, seed)
    mixed = make_route(32, 16, seed, redistributed=True)
    assert even.num_tokens == mixed.num_tokens == 64
    assert torch.equal(even.weights, mixed.weights)
    changes = even.expert_ids != mixed.expert_ids
    assert not changes[:-4].any()
    assert changes.sum() == 16
    even_counts, mixed_counts = [
        torch.bincount(r.expert_ids.flatten(), minlength=64) for r in (even, mixed)
    ]
    assert torch.equal(even_counts > 0, mixed_counts > 0)
    assert torch.sum(mixed_counts == 15) == torch.sum(mixed_counts == 17) == 16
    assert torch.sum((even_counts + 15) // 16) == 32
    assert torch.sum((mixed_counts + 15) // 16) == 48
    assert torch.equal(mixed.expert_ids, make_route(32, 16, seed, redistributed=True).expert_ids)


@pytest.mark.parametrize("pairs", [0, 1, 4, 8, 16])
def test_partial_crossings_at_fixed_total(pairs):
    even = make_route(32, 16, seed=73)
    r = make_route(32, 16, seed=73, crossing_pairs=pairs)
    assert r.num_tokens == even.num_tokens == 64
    assert torch.equal(r.weights, even.weights)
    expected = even.expert_ids.flatten().clone()
    # The old two-row donor replacement is the final (16-pair) case.
    expected[480 : 480 + pairs] = even.expert_ids.flatten()[496 : 496 + pairs]
    assert torch.equal(r.expert_ids.flatten(), expected)
    if pairs == 16:
        assert torch.equal(make_route(32, 16, 73, redistributed=True).expert_ids, r.expert_ids)
    counts = torch.bincount(r.expert_ids.flatten(), minlength=64)
    assert torch.sum(counts == 15) == torch.sum(counts == 17) == pairs
    assert torch.sum(counts == 16) == 32 - 2 * pairs
    assert torch.sum((counts + 15) // 16) == 32 + pairs


@pytest.mark.parametrize("pairs", [-1, 17, 1.5])
def test_invalid_crossing_count(pairs):
    with pytest.raises(ValueError, match="crossing_pairs"):
        make_route(32, 16, 73, crossing_pairs=pairs)


def test_infeasible_fixed_active_count():
    with pytest.raises(ValueError):
        make_route(8, 16, 3, redistributed=True)
