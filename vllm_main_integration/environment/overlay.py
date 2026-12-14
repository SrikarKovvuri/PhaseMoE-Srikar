"""Stage branch Python changes over a read-only symlink copy of the exact wheel."""

import argparse
import importlib.metadata as md
import os
import subprocess
from pathlib import Path

PIN = "349acd674cd14ca3e41774ebf9e6b134bb35bd07"


def build(checkout, dest):
    installed = Path(md.distribution("vllm").locate_file("")).resolve()
    diff = subprocess.check_output(
        ["git", "-C", checkout, "diff", "--name-only", "-z", PIN, "--", "vllm"]
    )
    added = subprocess.check_output(
        ["git", "-C", checkout, "ls-files", "--others", "--exclude-standard", "-z", "--", "vllm"]
    )
    paths = {Path(os.fsdecode(s)) for s in (diff + added).split(b"\0") if s}
    if not paths or any(p.suffix != ".py" or not (checkout / p).is_file() for p in paths):
        raise ValueError("Expected a Python-only patch without deletions")
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "vllm").mkdir()
    for path in (installed / "vllm").rglob("*"):
        rel = path.relative_to(installed)
        if "__pycache__" in rel.parts or rel in paths:
            continue
        target = dest / rel
        if path.is_dir():
            target.mkdir(exist_ok=True)
        else:
            target.symlink_to(path)
    for rel in paths:
        (dest / rel).parent.mkdir(exist_ok=True, parents=True)
        (dest / rel).symlink_to((checkout / rel).resolve())
    for path in installed.glob("vllm.libs"):
        (dest / path.name).symlink_to(path)
    print("\n".join(str(path) for path in sorted(paths)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    build(a.checkout, a.dest)
