"""Review the executable files on the pinned branch against a fixed upstream tip."""

import difflib
import hashlib
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PIN = "349acd674cd14ca3e41774ebf9e6b134bb35bd07"
REVIEW = "5ebc2038b252942fcd2a7c50f688deedf48dea31"
BASE = "vllm/model_executor/layers/fused_moe/"
FILES = [
    BASE + path
    for path in (
        "fused_moe.py",
        "experts/triton_moe.py",
        "moe_align_block_size.py",
        "router/fused_topk_router.py",
        "oracle/unquantized.py",
    )
] + ["csrc/moe/moe_align_sum_kernels.cu"]


def fetch(key):
    rev, path = key
    with urllib.request.urlopen(
        f"https://raw.githubusercontent.com/vllm-project/vllm/{rev}/{path}", timeout=30
    ) as r:
        return r.read()


def compare():
    keys = [(rev, path) for rev in (PIN, REVIEW) for path in FILES]
    with ThreadPoolExecutor(4) as pool:
        data = dict(zip(keys, pool.map(fetch, keys)))
    summary = {}
    for path in FILES:
        a, b = (data[rev, path] for rev in (PIN, REVIEW))
        diff = difflib.unified_diff(a.decode().splitlines(), b.decode().splitlines(), n=0)
        changes = [s for s in diff if s.startswith(("+", "-")) and not s.startswith(("+++", "---"))]
        summary[path] = dict(
            pin_sha256=hashlib.sha256(a).hexdigest(),
            review_sha256=hashlib.sha256(b).hexdigest(),
            changed_lines=len(changes),
            sample=changes[:12],
        )
    out = Path(__file__).with_name("source_review.json")
    out.write_text(json.dumps(dict(pin=PIN, review=REVIEW, files=summary), indent=2) + "\n")


if __name__ == "__main__":
    compare()
