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


def test_infeasible_fixed_active_count():
    with pytest.raises(ValueError):
        make_route(8, 16, 3, redistributed=True)
