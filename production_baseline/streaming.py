"""Load each original decoder layer only for its forward call in CPU route capture."""

import json
from collections import defaultdict
from pathlib import Path

import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM


def load_streamed(snapshot):
    snapshot = Path(snapshot)
    index = snapshot / "model.safetensors.index.json"
    if index.exists():
        locations = json.loads(index.read_text())["weight_map"]
    else:
        with safe_open(snapshot / "model.safetensors", framework="pt", device="cpu") as shard:
            locations = {key: "model.safetensors" for key in shard.keys()}
    config = AutoConfig.from_pretrained(snapshot, local_files_only=True)
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(
            config, torch_dtype=torch.bfloat16, attn_implementation="eager"
        )
    expected = set(dict(model.named_parameters()))
    if expected != set(locations):
        raise ValueError(
            f"Snapshot mismatch, missing={expected - set(locations)}, "
            f"extra={set(locations) - expected}"
        )
    names_by_layer = defaultdict(list)
    outside = []
    for name in expected:
        if name.startswith("model.layers."):
            names_by_layer[int(name.split(".")[2])].append(name)
        else:
            outside.append(name)

    def load_names(names):
        per_shard = defaultdict(list)
        for name in names:
            per_shard[locations[name]].append(name)
        for filename, group in per_shard.items():
            with safe_open(snapshot / filename, framework="pt", device="cpu") as shard:
                for name in group:
                    parent, _, leaf = name.rpartition(".")
                    owner = model.get_submodule(parent)
                    tensor = shard.get_tensor(name)
                    if tensor.dtype != torch.bfloat16 or tensor.shape != getattr(owner, leaf).shape:
                        raise ValueError(
                            f"Unexpected parameter {name}: {tensor.dtype}, {tensor.shape}"
                        )
                    setattr(owner, leaf, torch.nn.Parameter(tensor, requires_grad=False))

    def unload(layer, _args, output):
        for child in layer.modules():
            for name, parameter in list(child.named_parameters(recurse=False)):
                setattr(
                    child,
                    name,
                    torch.nn.Parameter(
                        torch.empty_like(parameter, device="meta"), requires_grad=False
                    ),
                )
        return output

    load_names(outside)
    for i, layer in enumerate(model.model.layers):

        def before(_module, _args, keys=names_by_layer[i]):
            load_names(keys)

        layer.register_forward_pre_hook(before)
        layer.register_forward_hook(unload)
    return model.eval()
