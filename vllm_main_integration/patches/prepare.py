"""Stage the research candidate in an explicitly named, clean, detached-from-main branch."""

import argparse
import difflib
import subprocess
from pathlib import Path

PIN = "349acd674cd14ca3e41774ebf9e6b134bb35bd07"
HERE = Path(__file__).resolve().parents[1]
REL = Path("vllm/model_executor/layers/fused_moe")


def prepare(repo, out):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()

    if git("rev-parse", "HEAD") != PIN or git("branch", "--show-current") in ("main", "", "master"):
        raise SystemExit("Use the isolated candidate branch at the pinned base commit")
    if git("status", "--porcelain"):
        raise SystemExit("Existing changes in candidate checkout")
    target = REL / "moe_align_block_size.py"
    old = (repo / target).read_text()
    marker = "    ops.moe_align_block_size(\n"
    assert old.count(marker) == 1
    new = old.replace(
        "from vllm.triton_utils import triton",
        "from vllm.model_executor.layers.fused_moe.small_align import (\n"
        "    small_align,\n    supports_small_align,\n)\nfrom vllm.triton_utils import triton",
    )
    new = new.replace(
        marker,
        """    if supports_small_align(
        topk_ids, block_size, num_experts, expert_map, scatter_idx, ignore_invalid_experts
    ):
        small_align(topk_ids, block_size, sorted_ids, expert_ids, num_tokens_post_pad)
        return sorted_ids, expert_ids, num_tokens_post_pad

"""
        + marker,
    )
    module = (HERE / "01_standalone_metadata/small_align.py").read_text()
    patch = []
    for rel, before, after in ((target, old, new), (REL / "small_align.py", "", module)):
        patch.extend(
            difflib.unified_diff(
                before.splitlines(True),
                after.splitlines(True),
                "a/" + rel.as_posix() if before else "/dev/null",
                "b/" + rel.as_posix(),
            )
        )
    out.write_text("".join(patch))
    subprocess.run(["git", "-C", str(repo), "apply", "--check", str(out.resolve())], check=True)
    subprocess.run(["git", "-C", str(repo), "apply", str(out.resolve())], check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout", type=Path)
    p.add_argument("patch", type=Path)
    args = p.parse_args()
    prepare(args.checkout, args.patch)
