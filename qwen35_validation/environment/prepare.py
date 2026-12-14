"""Stage and verify all 14 original checkpoint shards once, before GPU allocation."""

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from cross_hardware_validation.environment.prepare import verify_wheel

SPEC = json.loads(Path(__file__).with_name("checkpoint.json").read_text())


def digest(path, record):
    size = path.stat().st_size
    assert size == record["size"], path
    with path.open("rb") as f:
        if "sha256" in record:
            assert hashlib.file_digest(f, "sha256").hexdigest() == record["sha256"], path
        else:
            h = hashlib.sha1(f"blob {size}\0".encode())
            h.update(f.read())
            assert h.hexdigest() == record["blob"], path


def main():
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    root = Path("/weights/model")
    out = Path("/out/environment")
    out.mkdir(parents=True, exist_ok=True)
    env = verify_wheel()
    print("Wheel verified, downloading pinned checkpoint")
    snapshot_download(
        SPEC["repo"],
        revision=SPEC["revision"],
        local_dir=root,
        allow_patterns=list(SPEC["files"]),
        max_workers=4,
        token=False,
    )
    info = json.loads((root / "model.safetensors.index.json").read_text())
    entries = info["weight_map"]
    sizes = Counter()
    disk = 0
    assert set(entries.values()) == {k for k in SPEC["files"] if k.endswith(".safetensors")}
    for name, meta in SPEC["files"].items():
        path = root / name
        digest(path, meta)
        if not name.endswith(".safetensors"):
            continue
        disk += meta["size"]
        with safe_open(path, framework="pt", device="cpu") as shard:
            assert set(shard.keys()) == {k for k, v in entries.items() if v == name}
            for key in shard.keys():
                t = shard.get_slice(key)
                sizes[t.get_dtype()] += math.prod(t.get_shape())
        print("Verified", name)
    actual = sum(n * {"F32": 4, "BF16": 2}[k] for k, n in sizes.items())
    assert actual == info["metadata"]["total_size"] == 71903655008
    model = json.loads((root / "config.json").read_text())
    cfg = model["text_config"]
    assert [
        cfg[k]
        for k in (
            "num_hidden_layers",
            "hidden_size",
            "num_experts",
            "num_experts_per_tok",
            "moe_intermediate_size",
            "shared_expert_intermediate_size",
        )
    ] == [40, 2048, 256, 8, 512, 512]
    assert len(cfg["layer_types"]) == 40
    env.update(
        revision=SPEC["revision"],
        model=model,
        tensors=len(entries),
        elements=sizes,
        tensor_bytes=actual,
        disk_bytes=disk,
    )
    data = json.dumps(env, indent=2, sort_keys=True) + "\n"
    (out / "manifest.json").write_text(data)
    (root.parent / "ready.json").write_text(data)
    print("Verified", len(entries), "tensors", dict(sizes), actual, "bytes")


if __name__ == "__main__":
    main()
