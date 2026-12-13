"""Resident OLMoE layer-zero weights and disjoint inputs shared by all backends."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CAPTURE = HERE / "inputs" / "layer0.safetensors"


def load_weights(snapshot, device="cuda"):
    snapshot = Path(snapshot)
    config = json.loads((snapshot / "config.json").read_text())
    assert (
        config["hidden_size"],
        config["intermediate_size"],
        config["num_experts"],
        config["num_experts_per_tok"],
        config["norm_topk_prob"],
    ) == (2048, 1024, 64, 8, False)
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
    gate_up = torch.empty((64, 2048, 2048), dtype=torch.bfloat16, device=device)
    down = torch.empty((64, 2048, 1024), dtype=torch.bfloat16, device=device)
    router = torch.empty((64, 2048), dtype=torch.bfloat16, device=device)
    tensors = {"model.layers.0.mlp.gate.weight": router}
    for expert in range(64):
        prefix = f"model.layers.0.mlp.experts.{expert}."
        tensors[prefix + "gate_proj.weight"] = gate_up[expert, :1024]
        tensors[prefix + "up_proj.weight"] = gate_up[expert, 1024:]
        tensors[prefix + "down_proj.weight"] = down[expert]
    shards = defaultdict(list)
    for key, target in tensors.items():
        shards[index[key]].append((key, target))
    for filename, entries in shards.items():
        with safe_open(snapshot / filename, framework="pt", device="cpu") as f:
            for key, target in entries:
                src = f.get_tensor(key)
                assert src.shape == target.shape and src.dtype == target.dtype
                target.copy_(src)
    return gate_up, down, router


def load_x(kind, t, group, device="cuda", capture=CAPTURE, alternate=False):
    if not 0 <= group < 7 or t not in (1, 2, 3, 4, 8):
        raise ValueError((t, group))
    if kind == "prior_decode":
        if t != 1:
            raise ValueError("The archived decode steps belong to a single request")
        steps = load_file(str(ROOT / "production_baseline/raw/decode_io.safetensors"))
        x = steps[f"step_{1 + (group + int(alternate)) % 4}_layer_0_input"]
    elif kind == "synthetic":
        rng = torch.Generator().manual_seed(181 + 997 * group + int(alternate) * 37)
        x = torch.randn(t, 2048, generator=rng).bfloat16()
    else:
        base = 8 * group
        with safe_open(capture, framework="pt", device="cpu") as f:
            if kind == "mixed_decode":
                if group < 2 or t != 8:
                    raise ValueError("The remixed follow-up covers held-out T=8 only")
                # A Latin rectangle across the five held-out templates. Each topic/row
                # is unique across the five batches; the disjoint requests are reused
                # from the primary study, with a different batching policy.
                indices = [8 * (2 + (group - 2 + topic) % 5) + topic for topic in range(8)]
                x = f.get_tensor("decode")[indices].roll(int(alternate), 0)
            elif kind == "decode":
                rows = f.get_tensor("decode")[base : base + 8]
                # Change every row even when all eight independent requests are in use.
                x = rows.roll(int(alternate), 0)[:t]
            elif kind == "prefill":
                x = f.get_tensor("prefill")[base + int(alternate), -t:]
            else:
                raise ValueError(kind)
    return x.contiguous().to(device)


def fingerprint(tensor):
    data = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(data).hexdigest()


def fp32_oracle(x, w1, w2, prob, ids):
    """Independent expert loop with original assignment slots and FP32 reductions."""
    import torch.nn.functional as F

    slots = torch.empty(len(x), 8, x.shape[-1], device=x.device, dtype=torch.float32)
    for e in ids.unique().tolist():
        t, k = torch.where(ids == e)
        gate, up = F.linear(x[t].float(), w1[e].float()).chunk(2, dim=-1)
        down = F.linear(F.silu(gate) * up, w2[e].float())
        slots[t, k] = down * prob[t, k, None]
    return slots.sum(1)
