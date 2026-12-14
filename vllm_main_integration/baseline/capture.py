"""Capture phase-one prompts using the original, pinned pretrained CPU capture routine."""

import argparse
from pathlib import Path

from retest_vllm import capture as original


def prompts():
    subjects = (
        "a delayed train",
        "a small bread bakery",
        "a jazz rehearsal",
        "a mountain observatory",
        "a bike repair shop",
        "a science fair",
        "a neighborhood library",
        "a ceramics workshop",
    )
    forms = (
        "Describe one surprising thing you might notice at {s} on a rainy afternoon.",
        "Write a short story whose opening scene takes place at {s}.",
        "Return a JSON object with two fields describing an event involving {s}.",
        "Write a Python function that counts the number of visitors to {s}.",
        "If {n} people arrive at {s} and three leave, how many remain?",
        "Explain how gathering accurate data might help someone manage {s}.",
        "Write the first sentence of an email inviting a friend to visit {s}.",
    )
    # Some groups share a template, others mix topics and tasks. Each complete prompt is unique.
    rows = [
        forms[g if g in (0, 3) else (g + 2 * i) % 7].format(s=s, n=11 + g + i)
        for g in range(7)
        for i, s in enumerate(subjects)
    ]
    # Identify each request with meaningful context even when topic and form recur.
    days = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
    return [f"It is {days[j // 8]} morning. {row}" for j, row in enumerate(rows)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    original.PROMPTS = prompts()
    assert len(set(original.PROMPTS)) == 56
    original.capture(a.snapshot, a.output)
