"""Stage the complete public checkpoint. The three hashes are the upstream LFS oids."""

import hashlib
import importlib.metadata as md
import json
from pathlib import Path

REV = "6d84c48581ece794365f2b8e9cfb043c68ade9c5"
SHARDS = {
    "model-00001-of-00003.safetensors": "5e3cff7e367794685c241169072c940d200918617d5e2813f1c387dff52d845e",  # noqa: E501
    "model-00002-of-00003.safetensors": "15ef5c730ee3cfed7199498788cd2faf337203fc74b529625e7502cdd759f4a7",  # noqa: E501
    "model-00003-of-00003.safetensors": "a9abac4ac1b55c9adabac721a02fa39971f103eea9a65c310972b1246de76e04",  # noqa: E501
}
JSON_FILES = [
    "config.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
]
MODULES = {
    "fused_moe.py": "42823bace6b83907529adbe6380ac332862e188a4281565f93b8e6057cdd6d5b",
    "experts/triton_moe.py": "e5f80b1b101559711d4e02787d967bf1a1b950f6e3e5347ff6bac3715ba81291",
    "moe_align_block_size.py": "2addb33632b611b4c0df21f2b874dc1124d2fc867785f19f05d4ce33d4b872c6",
    "router/fused_topk_router.py": "152a2b28d21ec87e2594a3c2121b4ff2a3bc809b817121fc0018939bfc61bd75",  # noqa: E501
    "oracle/unquantized.py": "76fad9c7957c3997480c3e434617d5003c9312d80d13e6b714a0d24b97e9ce80",
}


def verify_wheel():
    dist = md.distribution("vllm")
    assert dist.version == "0.35.0rc1.dev914+g349acd674", dist.version
    for name, sha in MODULES.items():
        p = Path(dist.locate_file("vllm/model_executor/layers/fused_moe")) / name
        assert hashlib.sha256(p.read_bytes()).hexdigest() == sha, p
    return dict(
        vllm=dist.version,
        modules=MODULES,
        packages={d.name: d.version for d in md.distributions() if d.name},
    )


def main():
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers import AutoTokenizer

    root = Path("/weights/model")
    out = Path("/out/environment")
    out.mkdir(parents=True, exist_ok=True)
    manifest = verify_wheel()
    print("Verified vLLM source. Staging the full checkpoint", flush=True)
    if not (Path("/weights") / "ready.json").exists():
        snapshot_download(
            "allenai/OLMoE-1B-7B-0924",
            revision=REV,
            local_dir=root,
            allow_patterns=[*JSON_FILES, *SHARDS],
            max_workers=3,
        )
    index = json.loads((root / JSON_FILES[2]).read_text())["weight_map"]
    assert set(index.values()) == set(SHARDS)
    for name, digest in SHARDS.items():
        with (root / name).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == digest, name
        with safe_open(root / name, framework="pt", device="cpu") as f:
            assert set(f.keys()) == {k for k, v in index.items() if v == name}
        print("Verified", name, flush=True)
    cfg = json.loads((root / "config.json").read_text())
    assert [
        cfg[k]
        for k in (
            "num_hidden_layers",
            "num_experts",
            "num_experts_per_tok",
            "hidden_size",
            "intermediate_size",
        )
    ] == [16, 64, 8, 2048, 1024]
    assert cfg["norm_topk_prob"] is False
    tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
    assert len(tok.encode("PhaseMoE")) > 0
    manifest.update(
        revision=REV,
        weight_files=SHARDS,
        tensors=len(index),
        model=cfg,
        total_bytes=sum((root / p).stat().st_size for p in SHARDS),
    )
    data = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    (out / "manifest.json").write_text(data)
    (root.parent / "ready.json").write_text(data)
    print("Ready", len(index), "tensors", flush=True)


if __name__ == "__main__":
    main()
