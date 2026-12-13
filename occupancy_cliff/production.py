"""Pinned vLLM 0.11.2 reference paths for the expert occupancy study."""

from functools import lru_cache
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import torch

from production_baseline.vllm_backend import (
    SHA256,
    PublishedExperts,
    format_weights,
    load_published,
)

__all__ = ["format_weights", "load_published", "prepare", "public_call", "public_parity"]


def prepare(module, x, w_prepacked, r, cfg):
    """Return the staged full block and its isolated assignment-ordered down projection.

    Run the full block once after every input change before replaying its down
    projection in isolation. The native alignment and hidden activations are then
    valid. The down kernel writes [T, 8, H] into plan.z.
    """
    return PublishedExperts(module, x, w_prepacked, r, staged=True, config=dict(cfg))


@lru_cache(maxsize=1)
def _public_api():
    from vllm.model_executor.layers.fused_moe import fused_moe as implementation
    from vllm.model_executor.layers.fused_moe import override_config

    # Both the public framework AND the source-isolated harness must be this wheel.
    if (
        version("vllm") != "0.11.2"
        or sha256(Path(implementation.__file__).read_bytes()).hexdigest() != SHA256
    ):
        raise RuntimeError("Expected the public vLLM 0.11.2 runtime and pinned BF16 kernel source")
    return implementation, override_config


def public_call(x, packed_weights, r, cfg):
    """Bind input addresses and an exact vLLM config for single-host-thread comparisons.

    Apply the framework's temporary override on every eager invocation or graph
    capture. Replays then retain their captured launch parameters. The ID cast
    and all dynamic vLLM metadata/workspace construction remain inside the call.
    """
    implementation, override_config = _public_api()
    frozen = dict(cfg)

    def run():
        with override_config(frozen):
            return implementation.fused_experts(x, *packed_weights, r.weights, r.expert_ids.int())

    return run


@torch.inference_mode()
def public_parity(module, x, w_prepacked, r, cfg):
    """Verify the actual public kernel config, native parity and staged rounding differences."""
    implementation, override_config = _public_api()
    w1, w2 = w_prepacked
    with override_config(dict(cfg)):
        selected = implementation.try_get_optimal_moe_config(
            w1.shape, w2.shape, r.expert_ids.shape[1], None, x.shape[0]
        )
        if selected != cfg:
            raise RuntimeError(f"Requested {cfg}, public framework selected {selected}")
    stock = PublishedExperts(module, x, w_prepacked, r, staged=False, config=dict(cfg))
    staged = prepare(module, x, w_prepacked, r, cfg)
    reference = public_call(x, w_prepacked, r, cfg)()
    actual = stock.run()
    matched = staged.run()
    bitwise = torch.equal(reference, actual)
    finite = bool(torch.isfinite(reference).all() and torch.isfinite(matched).all())
    if not finite or not bitwise:
        raise RuntimeError(f"Public vLLM parity failed: finite={finite}, bitwise={bitwise}")
    diff = reference.float() - matched.float()
    return {
        "vllm_version": version("vllm"),
        "fused_moe_py_sha256": SHA256,
        "selected_config": dict(selected),
        "finite": finite,
        "public_stock_bitwise": bitwise,
        "shape": list(reference.shape),
        "dtype": str(reference.dtype),
        "staged_fraction_different_from_public": float((reference != matched).float().mean()),
        "staged_max_abs_vs_public": float(diff.abs().max()),
        "staged_rel_l2_vs_public": float(
            torch.linalg.vector_norm(diff)
            / torch.linalg.vector_norm(reference.float()).clamp_min(1e-12)
        ),
    }
