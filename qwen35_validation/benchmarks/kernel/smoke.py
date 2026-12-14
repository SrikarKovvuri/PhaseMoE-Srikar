"""Offline correctness smoke for a CUDA machine with the pinned vLLM environment."""

import tempfile
from pathlib import Path

import torch

from .design import SWEEP, catalog, matched_specs
from .engine import Bank, observed
from .safety import probe


@torch.inference_mode()
def smoke(root):
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeConfig

    cfg = Qwen3_5MoeConfig(architectures=["Qwen3_5MoeForConditionalGeneration"], dtype="bfloat16")
    cfg.text_config.dtype = torch.bfloat16
    cfg.save_pretrained(root)
    bank = Bank(root, 0, root, synthetic=True)
    print(bank.info)
    # Choose a small tile to exercise the address logic, not to measure performance.
    tile = catalog()[2]
    specs = matched_specs(tile)
    for t in SWEEP:
        x = torch.randn(t, 2048, device="cuda", dtype=torch.bfloat16)
        bank.warm(x)
        with bank.auto.context(t):
            expected = observed(bank.auto, x, None, None)
            expected["x"] = x.clone()
        result = bank.measure(x, specs, 11, 2, full=t == 8, expected=expected)
        if not result["passed"]:
            raise AssertionError(result["checks"])
        print(t, {a: p["path"] for a, p in result["dispatch"].items()})
        if t == 8:
            supplied = bank.measure(
                x, specs, 11, 2, ids=expected["ids"], weights=expected["weights"]
            )
            if not supplied["passed"]:
                raise AssertionError(supplied["checks"])
            tests = probe(bank, x, {k: tile for k in "BCDE"})
            failures = [r for r in tests if not r["passed"]]
            if failures:
                raise AssertionError(failures)
            print(f"Passed {len(tests)} routing and padding checks")


if __name__ == "__main__":
    from vllm.distributed import destroy_distributed_environment, destroy_model_parallel

    with tempfile.TemporaryDirectory(prefix="qwen-smoke-") as d:
        smoke(Path(d))
    destroy_model_parallel()
    destroy_distributed_environment()
