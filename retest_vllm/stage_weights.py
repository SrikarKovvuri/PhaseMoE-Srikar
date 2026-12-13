"""Optionally stage the three expert layers on a local fast filesystem before timing.

Use only as the layer benchmark --snapshot path. Full-model capture uses the original snapshot.
The standard safetensors shard retains each original name, shape, dtype and tensor byte string.
"""

import argparse
import hashlib
import json
import shutil
import struct
from pathlib import Path

import torch
from safetensors import safe_open


def stage(src, dst):
    dst.mkdir(parents=True, exist_ok=False)
    original = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    entries = {
        k: v
        for k, v in original.items()
        if k.startswith(tuple(f"model.layers.{i}.mlp." for i in (0, 8, 15)))
    }
    assert len(entries) == 3 * (1 + 3 * 64)
    for name in (
        "config.json",
        "generation_config.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
    ):
        shutil.copyfile(src / name, dst / name)
    index, hashes = {}, {}
    for layer in (0, 8, 15):
        keys = sorted(k for k in entries if k.startswith(f"model.layers.{layer}.mlp."))
        name = f"experts-{layer:02}.safetensors"
        spans, header, offset = {}, {}, 0
        for shard in sorted({entries[k] for k in keys}):
            with (src / shard).open("rb") as f:
                size = struct.unpack("<Q", f.read(8))[0]
                h = json.loads(f.read(size))
            for k in keys:
                if entries[k] != shard:
                    continue
                a, b = h[k]["data_offsets"]
                assert h[k]["dtype"] == "BF16"
                spans[k] = (shard, 8 + size + a, b - a)
                header[k] = dict(
                    dtype=h[k]["dtype"], shape=h[k]["shape"], data_offsets=[offset, offset + b - a]
                )
                offset += b - a
        h = json.dumps(header, separators=(",", ":")).encode()
        h += b" " * ((-len(h)) % 8)
        with (dst / name).open("xb") as out:
            out.write(struct.pack("<Q", len(h)))
            out.write(h)
            for k, (shard, at, nbytes) in spans.items():
                with (src / shard).open("rb") as f:
                    f.seek(at)
                    raw = f.read(nbytes)
                assert len(raw) == nbytes
                out.write(raw)
                hashes[k] = hashlib.sha256(raw).hexdigest()
                index[k] = name
        with safe_open(dst / name, framework="pt", device="cpu") as f:
            for k in keys:
                assert (
                    hashlib.sha256(f.get_tensor(k).view(torch.uint8).numpy()).hexdigest()
                    == hashes[k]
                )
        print(f"Verified {len(keys)} original tensor byte strings in layer {layer}", flush=True)
    (dst / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=index)))
    return hashes


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    a = p.parse_args()
    hashes = stage(a.snapshot, a.dest)
    with a.manifest.open("x", encoding="utf8") as f:
        json.dump(
            dict(revision="6d84c48581ece794365f2b8e9cfb043c68ade9c5", tensors=hashes), f, indent=2
        )
        f.write("\n")
