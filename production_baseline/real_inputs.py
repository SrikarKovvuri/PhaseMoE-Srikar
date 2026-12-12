"""Read one pretrained OLMoE expert bank in PhaseMoE's [expert, input, output] layout."""

import json
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open


def load_layer_weights(snapshot, layer, device="cuda"):
    snapshot = Path(snapshot)
    cfg = json.loads((snapshot / "config.json").read_text())
    experts = cfg["num_experts"]
    h, i = cfg["hidden_size"], cfg["intermediate_size"]
    if not 0 <= layer < cfg["num_hidden_layers"]:
        raise ValueError(f"Layer {layer} is outside the checkpoint")
    index = snapshot / "model.safetensors.index.json"
    if index.exists():
        locations = json.loads(index.read_text())["weight_map"]
    else:
        with safe_open(snapshot / "model.safetensors", framework="pt", device="cpu") as shard:
            locations = {key: "model.safetensors" for key in shard.keys()}
    shapes = {"gate": (h, i), "up": (h, i), "down": (i, h)}
    bank = {
        name: torch.empty((experts, *shape), dtype=torch.bfloat16, device="cpu")
        for name, shape in shapes.items()
    }
    groups = defaultdict(list)
    for expert in range(experts):
        for name in shapes:
            key = f"model.layers.{layer}.mlp.experts.{expert}.{name}_proj.weight"
            groups[locations[key]].append((key, expert, name))
    for filename, entries in groups.items():
        with safe_open(snapshot / filename, framework="pt", device="cpu") as shard:
            for key, expert, name in entries:
                weight = shard.get_tensor(key)
                if weight.dtype != torch.bfloat16 or weight.T.shape != shapes[name]:
                    raise ValueError(f"Unexpected parameter {key}: {weight.shape}, {weight.dtype}")
                bank[name][expert].copy_(weight.T)
    return {name: tensor.to(device) for name, tensor in bank.items()}
